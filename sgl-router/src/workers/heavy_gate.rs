// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Pool-wide and per-worker concurrency gate for heavy (variance-wall) requests.
//!
//! Large cold prompts (e.g. >= 300K tokens) or image-heavy multimodal requests
//! (e.g. >= 30 images) exhibit high service-time variance ($C_s^2$) and can block
//! an entire prefill worker for tens of seconds. Bounding concurrent heavy
//! requests per prefill worker and across the pool prevents head-of-line blocking
//! without hurting short or cache-warm traffic.
//!
//! Slots are acquired atomically via CAS right before dispatch and held on the
//! prefill leg's RAII `LoadGuards`, so a slot is released the instant prefill
//! completes rather than being held while decode streams tokens.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::workers::Worker;

/// Rejection reason when the heavy-request gate refuses acquisition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeavyGateRejection {
    PoolLimit,
    WorkerLimit,
}

impl HeavyGateRejection {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PoolLimit => "heavy_req_pool_limit",
            Self::WorkerLimit => "heavy_req_worker_limit",
        }
    }
}

/// RAII guard holding one pool-wide heavy slot and/or one per-worker heavy slot.
#[must_use = "HeavyRequestGuard must be held for the prefill leg's lifetime"]
#[derive(Debug)]
pub struct HeavyRequestGuard {
    pool_inflight: Option<Arc<AtomicUsize>>,
    worker_inflight: Option<Arc<AtomicUsize>>,
}

impl Drop for HeavyRequestGuard {
    fn drop(&mut self) {
        if let Some(worker) = &self.worker_inflight {
            worker.fetch_sub(1, Ordering::Relaxed);
        }
        if let Some(pool) = &self.pool_inflight {
            pool.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// Lock-free handle allowing dynamic admission config reloads to update the
/// pool and per-worker heavy-request caps in place without replacing the gate.
#[derive(Debug, Clone)]
pub struct HeavyGateLimitsHandle {
    max_pool: Arc<AtomicUsize>,
    max_per_worker: Arc<AtomicUsize>,
}

impl HeavyGateLimitsHandle {
    /// Atomically update concurrency caps (`None` or `Some(0)` disables the cap).
    /// Any already-held [`HeavyRequestGuard`]s continue to decrement cleanly on drop.
    pub fn update_limits(&self, max_pool: Option<usize>, max_per_worker: Option<usize>) {
        self.max_pool
            .store(max_pool.unwrap_or(0), Ordering::Release);
        self.max_per_worker
            .store(max_per_worker.unwrap_or(0), Ordering::Release);
    }
}

/// Router-wide concurrency tracker for heavy requests.
///
/// Caps are stored in atomics (`0` = unlimited, `n >= 1` = `Some(n)`) so
/// dynamic ConfigMap / file reloads can update or disable the gate in place
/// with zero lock contention on the hot path.
#[derive(Debug)]
pub struct HeavyRequestGate {
    pool_inflight: Arc<AtomicUsize>,
    max_pool: Arc<AtomicUsize>,
    max_per_worker: Arc<AtomicUsize>,
}

impl Default for HeavyRequestGate {
    fn default() -> Self {
        Self::new(None, None)
    }
}

impl HeavyRequestGate {
    pub fn new(max_pool: Option<usize>, max_per_worker: Option<usize>) -> Self {
        Self {
            pool_inflight: Arc::new(AtomicUsize::new(0)),
            max_pool: Arc::new(AtomicUsize::new(max_pool.unwrap_or(0))),
            max_per_worker: Arc::new(AtomicUsize::new(max_per_worker.unwrap_or(0))),
        }
    }

    pub fn limits_handle(&self) -> HeavyGateLimitsHandle {
        HeavyGateLimitsHandle {
            max_pool: Arc::clone(&self.max_pool),
            max_per_worker: Arc::clone(&self.max_per_worker),
        }
    }

    pub fn update_limits(&self, max_pool: Option<usize>, max_per_worker: Option<usize>) {
        self.max_pool
            .store(max_pool.unwrap_or(0), Ordering::Release);
        self.max_per_worker
            .store(max_per_worker.unwrap_or(0), Ordering::Release);
    }

    fn load_cap(atom: &AtomicUsize) -> Option<usize> {
        let v = atom.load(Ordering::Acquire);
        (v > 0).then_some(v)
    }

    pub fn is_limited(&self) -> bool {
        Self::load_cap(&self.max_pool).is_some() || Self::load_cap(&self.max_per_worker).is_some()
    }

    pub fn pool_inflight(&self) -> usize {
        self.pool_inflight.load(Ordering::Relaxed)
    }

    pub fn max_pool(&self) -> Option<usize> {
        Self::load_cap(&self.max_pool)
    }

    pub fn max_per_worker(&self) -> Option<usize> {
        Self::load_cap(&self.max_per_worker)
    }

    /// Fast non-mutating check before worker selection.
    pub fn pool_saturated(&self) -> bool {
        Self::load_cap(&self.max_pool)
            .is_some_and(|cap| self.pool_inflight.load(Ordering::Relaxed) >= cap)
    }

    /// Non-mutating check for filtering workers in legacy routing.
    pub fn worker_saturated(&self, worker: &Worker) -> bool {
        Self::load_cap(&self.max_per_worker)
            .is_some_and(|cap| worker.heavy_inflight() >= cap)
    }

    /// Atomically claim pool and per-worker heavy slots for `worker`.
    /// If the per-worker CAS loses a race, the pool slot is rolled back cleanly.
    pub fn try_acquire(
        &self,
        worker: &Worker,
    ) -> Result<Option<HeavyRequestGuard>, HeavyGateRejection> {
        let max_pool = Self::load_cap(&self.max_pool);
        let max_per_worker = Self::load_cap(&self.max_per_worker);
        if max_pool.is_none() && max_per_worker.is_none() {
            return Ok(None);
        }
        let pool_slot = match max_pool {
            Some(cap) => {
                if !try_increment_below(&self.pool_inflight, cap) {
                    return Err(HeavyGateRejection::PoolLimit);
                }
                Some(Arc::clone(&self.pool_inflight))
            }
            None => None,
        };
        let worker_slot = match max_per_worker {
            Some(cap) => match worker.try_claim_heavy_slot(cap) {
                Some(counter) => Some(counter),
                None => {
                    if let Some(pool) = pool_slot {
                        pool.fetch_sub(1, Ordering::Relaxed);
                    }
                    return Err(HeavyGateRejection::WorkerLimit);
                }
            },
            None => None,
        };
        Ok(Some(HeavyRequestGuard {
            pool_inflight: pool_slot,
            worker_inflight: worker_slot,
        }))
    }
}

pub(crate) fn try_increment_below(counter: &AtomicUsize, cap: usize) -> bool {
    let mut current = counter.load(Ordering::Relaxed);
    loop {
        if current >= cap {
            return false;
        }
        match counter.compare_exchange_weak(
            current,
            current + 1,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => return true,
            Err(observed) => current = observed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};

    fn prefill_worker(id: &str) -> Worker {
        Worker::new(WorkerSpec {
            id: WorkerId(id.into()),
            url: format!("http://{id}:30000"),
            mode: WorkerMode::Prefill,
            model_ids: vec![ModelId("m".into())],
            ..Default::default()
        })
    }

    #[test]
    fn enforces_per_worker_and_pool_caps_with_raii_release() {
        let gate = HeavyRequestGate::new(Some(2), Some(1));
        let w1 = prefill_worker("p1");
        let w2 = prefill_worker("p2");
        let w3 = prefill_worker("p3");

        let g1 = gate.try_acquire(&w1).unwrap().unwrap();
        assert_eq!(gate.pool_inflight(), 1);
        assert_eq!(w1.heavy_inflight(), 1);

        // Same worker hits per-worker limit and rolls back pool_inflight cleanly.
        assert_eq!(
            gate.try_acquire(&w1).unwrap_err(),
            HeavyGateRejection::WorkerLimit
        );
        assert_eq!(gate.pool_inflight(), 1);
        assert_eq!(w1.heavy_inflight(), 1);

        // Second worker succeeds and saturates pool cap (2).
        let g2 = gate.try_acquire(&w2).unwrap().unwrap();
        assert_eq!(gate.pool_inflight(), 2);
        assert_eq!(w2.heavy_inflight(), 1);

        // Third worker hits pool limit.
        assert_eq!(
            gate.try_acquire(&w3).unwrap_err(),
            HeavyGateRejection::PoolLimit
        );
        assert_eq!(w3.heavy_inflight(), 0);

        // Dropping g1 frees both pool and w1 slots.
        drop(g1);
        assert_eq!(gate.pool_inflight(), 1);
        assert_eq!(w1.heavy_inflight(), 0);

        let g3 = gate.try_acquire(&w3).unwrap().unwrap();
        assert_eq!(gate.pool_inflight(), 2);
        drop(g2);
        drop(g3);
        assert_eq!(gate.pool_inflight(), 0);
        assert_eq!(w2.heavy_inflight(), 0);
        assert_eq!(w3.heavy_inflight(), 0);
    }

    #[test]
    fn multithreaded_cas_contention_never_leaks_pool_or_worker_slots() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        let gate = Arc::new(HeavyRequestGate::new(Some(3), Some(1)));
        let w1 = Arc::new(prefill_worker("p1"));
        let w2 = Arc::new(prefill_worker("p2"));

        // Hold w1 already at cap=1 so every thread targeting w1 must lose the
        // per-worker CAS and roll back its tentatively claimed pool slot.
        let held_w1 = gate.try_acquire(&w1).unwrap().unwrap();
        assert_eq!(gate.pool_inflight(), 1);

        let threads = 16;
        let barrier = Arc::new(Barrier::new(threads));
        let mut handles = Vec::with_capacity(threads);
        for i in 0..threads {
            let gate = Arc::clone(&gate);
            let target = if i % 2 == 0 {
                Arc::clone(&w1)
            } else {
                Arc::clone(&w2)
            };
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                for _ in 0..200 {
                    if let Ok(Some(guard)) = gate.try_acquire(&target) {
                        assert!(gate.pool_inflight() <= 3);
                        assert!(target.heavy_inflight() <= 1);
                        drop(guard);
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(gate.pool_inflight(), 1, "no pool slot leak on CAS rollback");
        assert_eq!(w1.heavy_inflight(), 1);
        assert_eq!(w2.heavy_inflight(), 0, "no worker slot leak");
        drop(held_w1);
        assert_eq!(gate.pool_inflight(), 0);
        assert_eq!(w1.heavy_inflight(), 0);
    }

    #[test]
    fn dynamic_limit_updates_take_effect_without_leaking_inflight_guards() {
        let gate = HeavyRequestGate::new(Some(2), Some(1));
        let handle = gate.limits_handle();
        let w1 = prefill_worker("p1");
        let w2 = prefill_worker("p2");

        let g1 = gate.try_acquire(&w1).unwrap().unwrap();
        let g2 = gate.try_acquire(&w2).unwrap().unwrap();
        assert_eq!(gate.pool_inflight(), 2);

        // Lower pool cap to 1 while 2 guards are live; further acquisitions block.
        handle.update_limits(Some(1), Some(1));
        assert!(gate.pool_saturated());
        assert_eq!(
            gate.try_acquire(&w1).unwrap_err(),
            HeavyGateRejection::PoolLimit
        );

        // Disable via kill-switch (None, None) while guards are still held.
        handle.update_limits(None, None);
        assert!(!gate.is_limited());
        assert!(!gate.pool_saturated());
        assert!(gate.try_acquire(&w1).unwrap().is_none());

        // Existing guards still decrement cleanly to 0 on drop.
        drop(g1);
        drop(g2);
        assert_eq!(gate.pool_inflight(), 0);
        assert_eq!(w1.heavy_inflight(), 0);
        assert_eq!(w2.heavy_inflight(), 0);

        // Re-enable at cap=1 and verify enforcement resumes cleanly.
        handle.update_limits(Some(1), Some(1));
        let g3 = gate.try_acquire(&w1).unwrap().unwrap();
        assert_eq!(
            gate.try_acquire(&w2).unwrap_err(),
            HeavyGateRejection::PoolLimit
        );
        drop(g3);
        assert_eq!(gate.pool_inflight(), 0);
    }
}
