
#include <cuda_runtime.h>
#include <stdint.h>
// Same SM100 relaxed multicast stores and two external barriers as R19.
// Store raw 16B lanes. No FP arithmetic on cache bytes.
__device__ __forceinline__ void publish(uint4 *dst, uint4 value) {
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
        :: "l"(dst), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w) : "memory");
}

template<class I>
__global__ void direct(const uint4 *__restrict__ src, const I *__restrict__ idx,
                       const int4 *__restrict__ desc, uint4 *mc,
                       int rank, unsigned total, unsigned padded) {
    int4 d = desc[blockIdx.y];
    unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (!rank && !blockIdx.y) {
        for (unsigned j=i; j<36*(padded-total); j+=gridDim.x*blockDim.x)
            publish(mc+36*total+j, make_uint4(0,0,0,0));
    }
    unsigned u = i/36, r = 8*u + rank;
    if (r >= (unsigned)d.z) return;
    unsigned phys = (unsigned)idx[d.y+u];
    publish(mc+36*(d.x+r)+i%36, src[36*phys+i%36]);
}

__global__ void restore(const uint4 *__restrict__ wire, uint4 *__restrict__ out,
                        const int4 *__restrict__ desc, unsigned stride,
                        unsigned total, unsigned padded) {
    int4 d = desc[blockIdx.y];
    unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (!blockIdx.y) {
        for (unsigned j=i; j<36*(padded-total); j+=gridDim.x*blockDim.x)
            out[36*total+j] = make_uint4(0,0,0,0);
    }
    if (i >= 36u*d.z) return;
    unsigned r=i/36, at=(r&7)*stride+d.w+(r>>3);
    out[36u*d.x+i]=wire[36u*at+i%36];
}

extern "C" int direct62(const uint4 *src,const void *idx,const int4 *desc,
                        uint4 *mc,int bits,int n,int longest,int rank,int total,int pad,
                        cudaStream_t stream) {
    dim3 grid((((longest+7)/8)*36+255)/256,n);
    if (bits==32)
        direct<<<grid,256,0,stream>>>(src,(const int32_t*)idx,desc,mc,rank,total,pad);
    else if (bits==64)
        direct<<<grid,256,0,stream>>>(src,(const int64_t*)idx,desc,mc,rank,total,pad);
    else return -1;
    return (int)cudaGetLastError();
}
extern "C" int vector62(const uint4 *wire,uint4 *out,const int4 *desc,
                        int n,int longest,int stride,int total,int pad,cudaStream_t stream) {
    restore<<<dim3((longest*36+255)/256,n),256,0,stream>>>(wire,out,desc,stride,total,pad);
    return (int)cudaGetLastError();
}
