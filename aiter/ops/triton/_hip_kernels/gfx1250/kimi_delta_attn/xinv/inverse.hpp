// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
// Register-only inverse of a unit lower triangular 32 x 32 matrix, for one gfx1250 wave of 32 lanes.
// Every function takes a full wave. Without __HIP__ a wave is an array of 32 values: a program on
// the CPU can then check the masks and updates, it has to define product().
#pragma once

// Optional compiler scheduling fence between groups of K=32 products.
// Does not synchronize threads or emit an ISA barrier.
#ifndef FI_GROUP_K
#define FI_GROUP_K 0
#endif
#ifndef FI_AHEAD
#define FI_AHEAD 0
#endif
#ifndef FI_WORD
#define FI_WORD 1
#endif
namespace fi {
#if defined(__HIP__)
#define FI_INLINE __attribute__((device,always_inline)) inline
#else
#define FI_INLINE __attribute__((always_inline)) inline
#endif
using F8 = float __attribute__((ext_vector_type(8)));
using U8 = unsigned short __attribute__((ext_vector_type(8)));
using U16 = unsigned short __attribute__((ext_vector_type(16)));
using H8 = _Float16 __attribute__((ext_vector_type(8)));
using H16 = _Float16 __attribute__((ext_vector_type(16)));
using I4 = unsigned __attribute__((ext_vector_type(4)));
struct Beta {
    float r0, r1;
    F8 c0, c1;
};

#if defined(__AMDGCN__) || defined(__HIP__)
template<class T> using W = T;
template<class Op, class... Args> FI_INLINE auto lanes(Op op, const Args&... a) {
    return op(__builtin_amdgcn_workitem_id_x() & 31, a...);
}
FI_INLINE F8 product(H16 col, H16 row, F8 acc) {
    return __builtin_amdgcn_wmma_f32_16x16x32_f16(0,col,0,row,0,acc,false,false);
}
FI_INLINE F8 product(U16 col, U16 row, F8 acc) {
    using B16 = __bf16 __attribute__((ext_vector_type(16)));
    return __builtin_amdgcn_wmma_f32_16x16x32_bf16(
        0,__builtin_bit_cast(B16,col),0,__builtin_bit_cast(B16,row),0,acc,false,false);
}
#else
template<class T> struct W { T v[32]; };
template<class Op, class... Args> FI_INLINE auto lanes(Op op, const Args&... a) {
    W<decltype(op(0,a.v[0]...))> y;
    for (unsigned i=0;i<32;++i) y.v[i]=op(i,a.v[i]...);
    return y;
}
template<class T> W<F8> product(const W<T>& col, const W<T>& row, const W<F8>& acc);
#endif

struct Inputs { W<U16> kp0,ki0,kp1,ki1; };
struct Gram { W<F8> d0,t0,d1,t1,x,xt; };
struct Result { W<H8> lo,hi,cross; };

// r is the 16-row index. Each lane owns columns c ... c+7.
// Src0 holds columns of a product, src1 holds rows, accumulator is row-oriented.
template<class Load> FI_INLINE Gram gram(const Load& load,const W<Beta>& b) {
    Gram g={};
#if FI_AHEAD
    auto current=load(0);
#endif
    #pragma unroll
    for(unsigned k=0;k<4;k++) {
#if FI_AHEAD
        const auto z=current;
        if(k<3) current=load(k+1);
#if defined(__AMDGCN__)
        __builtin_amdgcn_sched_barrier(0);
#endif
#else
        const auto z=load(k);
#endif
        g.d0=product(z.ki0,z.kp0,g.d0);
        g.t0=product(z.kp0,z.ki0,g.t0);
        g.d1=product(z.ki1,z.kp1,g.d1);
        g.t1=product(z.kp1,z.ki1,g.t1);
        g.x =product(z.ki0,z.kp1,g.x);
        g.xt=product(z.kp1,z.ki0,g.xt);
#if defined(__AMDGCN__) && (FI_GROUP_K > 0)
        if ((k+1)%FI_GROUP_K==0 && k<3) __builtin_amdgcn_sched_barrier(0);
#endif
    }
    // Apply beta on the original *row*, also in the transposed tiles.
    g.d0=lanes([](unsigned l,F8 v,Beta bt) {
        F8 z={};
        #pragma unroll
        for(unsigned j=0;j<8;++j) z[j]=(l&15)>((l>>4)*8+j)? -v[j]*bt.r0 : 0.f;
        return z;
    },g.d0,b);
    g.d1=lanes([](unsigned l,F8 v,Beta bt) {
        F8 z={};
        #pragma unroll
        for(unsigned j=0;j<8;++j) z[j]=(l&15)>((l>>4)*8+j)? -v[j]*bt.r1 : 0.f;
        return z;
    },g.d1,b);
    g.t0=lanes([](unsigned l,F8 v,Beta bt) {
        F8 z={};
        #pragma unroll
        for(unsigned j=0;j<8;++j) z[j]=(l&15)<((l>>4)*8+j)? -v[j]*bt.c0[j] : 0.f;
        return z;
    },g.t0,b);
    g.t1=lanes([](unsigned l,F8 v,Beta bt) {
        F8 z={};
        #pragma unroll
        for(unsigned j=0;j<8;++j) z[j]=(l&15)<((l>>4)*8+j)? -v[j]*bt.c1[j] : 0.f;
        return z;
    },g.t1,b);
    g.x=lanes([](unsigned,F8 v,Beta bt){return -v*bt.r1;},g.x,b);
    g.xt=lanes([](unsigned,F8 v,Beta bt){return -v*bt.c1;},g.xt,b);
    return g;
}

FI_INLINE H8 fp16(F8 a) { return __builtin_convertvector(a,H8); }
FI_INLINE H16 join(H8 a,H8 b) {
    return __builtin_shufflevector(a,b,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
}
FI_INLINE U16 join(U8 a,U8 b) {
    return __builtin_shufflevector(a,b,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
}

// L covers right sibling rows and left sibling columns. The sibling block
// is always contained in the 8 columns of a half-wave for levels 0..3.
template<unsigned Level> FI_INLINE H8 left(unsigned lane,H8 x) {
    static_assert(Level<4);
    constexpr unsigned n=1u<<Level;
    const unsigned q=(lane&15)-(lane>>4)*8;
#if FI_WORD
    I4 a=__builtin_bit_cast(I4,x),y={};
    #pragma unroll
    for(unsigned part=0;part<4;++part){
        unsigned j=part*2;
        unsigned mask=n==1?0x0000ffffu:0xffffffffu;
        if((j & n)==0)
            y[part]=a[part] & (q/n==j/n+1?mask:0u);
    }
    return __builtin_bit_cast(H8,y);
#else
    H8 y={};
    #pragma unroll
    for(unsigned j=0;j<8;++j)
        if((j & n)==0)
            y[j]=q/n==j/n+1 ? x[j] : (_Float16)0;
    return y;
#endif
}
FI_INLINE H8 upper(unsigned lane,H8 x) {
#if FI_WORD
    int q=int(lane&15)-int(lane>>4)*8;
    I4 y=__builtin_bit_cast(I4,x);
    #pragma unroll
    for(int p=0;p<4;p++){
        unsigned keep=q<2*p?0xffffffffU:q==2*p?0xffff0000U:0U;
        y[p]&=keep;
    }
    return __builtin_bit_cast(H8,y);
#else
    H8 y={};
    #pragma unroll
    for(unsigned j=0;j<8;++j)
        y[j]=(lane&15)<(lane>>4)*8+j ? x[j] : (_Float16)0;
    return y;
#endif
}
template<bool High> FI_INLINE W<H16> padded(const W<F8>& x) {
    return lanes([](unsigned,F8 a){
        return High?join(H8{},fp16(a)):join(fp16(a),H8{});
    },x);
}
FI_INLINE W<H8> diagonal(const W<F8>& x) {
    return lanes([](unsigned lane,F8 a) {
#if FI_WORD
        int q=int(lane&15)-int(lane>>4)*8;
        I4 y=__builtin_bit_cast(I4,fp16(a));
        #pragma unroll
        for(int p=0;p<4;p++){
            unsigned keep=q>2*p+1?0xffffffffU:q==2*p+1?0x0000ffffU:0U;
            unsigned ones=q==2*p?0x3c00U:q==2*p+1?0x3c000000U:0U;
            y[p]=(y[p]&keep)|ones;
        }
        return __builtin_bit_cast(H8,y);
#else
        H8 y={};
        #pragma unroll
        for(unsigned j=0;j<8;++j) {
            unsigned row=lane&15,col=(lane>>4)*8+j;
            y[j]=row==col ? (_Float16)1 : row>col ? (_Float16)a[j] : (_Float16)0;
        }
        return y;
#endif
    },x);
}

// Preserve each nonzero contribution in its original half of a K32 reduction.
// U=D0+D1^T and V=D0^T+D1 are strict lower plus strict upper, disjoint.
struct Packed { W<F8> u,v,x,xt; };
template<unsigned Level> FI_INLINE Packed merge(Packed p) {
    const auto a=lanes([](unsigned l,F8 x){
        H8 v=fp16(x);
        return join(left<Level>(l,v),upper(l,v));
    },p.u);
    const auto b=lanes([](unsigned l,F8 x){
        H8 v=fp16(x);
        return join(upper(l,v),left<Level>(l,v));
    },p.v);
    const auto c=padded<true>(p.xt);
    // All four products see old operands, before any update.
    return {product(b,a,p.u),product(a,b,p.v),product(c,b,p.x),product(b,c,p.xt)};
}
FI_INLINE Result inverse_packed(Gram g) {
    auto combine=[](unsigned l,F8 d,F8 t) {
        F8 out={};
        #pragma unroll
        for(unsigned j=0;j<8;++j) out[j]=(l&15)>(l>>4)*8+j? d[j] : t[j];
        return out;
    };
    Packed p={lanes(combine,g.d0,g.t1),lanes(combine,g.d1,g.t0),g.x,g.xt};
    p=merge<0>(p);
    p=merge<1>(p);
    p=merge<2>(p);
    p=merge<3>(p);
    const auto t0=lanes([](unsigned l,F8 x){return join(upper(l,fp16(x)),H8{});},p.v);
    // Final merge uses the updated lower-left tile and strict D0 only.
    auto cross=product(t0,padded<false>(p.x),p.x);
    return {diagonal(p.u),diagonal(p.v),lanes([](unsigned,F8 x){return fp16(x);},cross)};
}

// Independent uncompressed schedule. D0 and D1 use different WMMAs.
template<unsigned Level> FI_INLINE Gram separate(Gram g) {
    auto l0=lanes([](unsigned l,F8 x){return join(left<Level>(l,fp16(x)),H8{});},g.d0);
    auto l1=lanes([](unsigned l,F8 x){return join(H8{},left<Level>(l,fp16(x)));},g.d1);
    auto t0=padded<false>(g.t0),t1=padded<true>(g.t1),tx=padded<true>(g.xt);
    return {product(t0,l0,g.d0),product(l0,t0,g.t0),
            product(t1,l1,g.d1),product(l1,t1,g.t1),
            product(tx,l1,g.x),product(l1,tx,g.xt)};
}
FI_INLINE Result inverse_separate(Gram g) {
    g=separate<0>(g);
    g=separate<1>(g);
    g=separate<2>(g);
    g=separate<3>(g);
    auto cross=product(padded<false>(g.t0),padded<false>(g.x),g.x);
    return {diagonal(g.d0),diagonal(g.d1),lanes([](unsigned,F8 x){return fp16(x);},cross)};
}
} // namespace fi
