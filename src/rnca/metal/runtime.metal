#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
// One threadgroup owns an invocation. All layers synchronize device residuals.
// ALU values are computed ONLY by sparse coef*a*relu(b) weight expressions.
kernel void machine(
 device const int *code [[buffer(0)]], device const int *meta [[buffer(1)]],
 device const float *weights [[buffer(2)]], device int *regs [[buffer(3)]],
 device int *state [[buffer(4)]], device int *pending [[buffer(5)]],
 device int *dirty [[buffer(6)]], device int *objects [[buffer(7)]],
 device int *shadow [[buffer(8)]], device const int *input [[buffer(9)]],
 device int *output [[buffer(10)]], device int *ctx [[buffer(11)]],
 device float *global_x [[buffer(12)]], device const int *cfg [[buffer(13)]],
 device const int *ranks [[buffer(14)]], device int *valid [[buffer(15)]],
 uint tid [[thread_index_in_threadgroup]], uint3 group_size [[threads_per_threadgroup]],
 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
 uint nt=group_size.x;
 #if SHARED_RESIDUAL
 threadgroup float local_x[6912];
 threadgroup float *x=local_x;
 #define RESIDUAL_MEMORY mem_flags::mem_threadgroup
 #else
 device float *x=global_x;
 #define RESIDUAL_MEMORY mem_flags::mem_device
 #endif
 #if COOPERATIVE_TERMS
 threadgroup float terms_buffer[WORKGROUP_THREADS/NODE_LANES*64];
 #endif
 threadgroup int v[8];
 int stride=cfg[6]+3;
 if(tid==0) {
   if(ctx[10]==110) {regs[ctx[8]]=ctx[7];valid[ctx[8]]=1;}
   ctx[10]=0;
 }
 threadgroup_barrier(mem_flags::mem_device);
 while(true) {
   if(tid==0) {
     v[0]=0;
     if(ctx[9]) v[0]=1;
     else if(ctx[1]>=cfg[1]) {ctx[4]=1;ctx[9]=1;v[0]=1;}
     else if(ctx[0]<0 || ctx[0]>=cfg[0]) {ctx[4]=3;ctx[9]=1;v[0]=1;}
     if(!v[0]) {
       int pc=ctx[0]++;
       ctx[1]++;
       for(int i=0;i<5;i++) v[i+1]=code[pc*5+i];
       int op=v[1],d=v[2],a=v[3],b=v[4],c=v[5];
       bool defined=true;
       if(op<100) {int arity=meta[op*8+7];defined=valid[a] && (arity<2 || valid[b]) && (arity<3 || valid[c]);}
       else if(op==101) defined=valid[a];
       else if(op==103 || op==106 || op==108 || op==112 || op==115 || op==116) defined=valid[d];
       else if(op==110 || op==111 || op==113) defined=valid[a] && valid[b];
       else if(op==114) defined=valid[d] && valid[a] && valid[b];
       if(!defined) {ctx[4]=12;ctx[9]=1;v[0]=1;}
     }
   }
   threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
   if(v[0]) break;
   int op=v[1],d=v[2],a=v[3],b=v[4],c=v[5];
   if(op<100) {
     int dir=op*8;
     int dims=meta[dir], nl=meta[dir+1], lo=meta[dir+2];
     int fo=meta[dir+3], nf=meta[dir+4], ro=meta[dir+5], nr=meta[dir+6];
     for(int i=tid;i<dims;i+=nt) x[i]=i==0?1.0f:0.0f;
     threadgroup_barrier(RESIDUAL_MEMORY);
     for(int f=tid;f<nf;f+=nt) {
       int col=meta[fo+3*f],arg=meta[fo+3*f+1],bit=meta[fo+3*f+2];
       uint word=as_type<uint>(regs[arg==0?a:arg==1?b:c]);
       x[col]=float((word>>uint(bit))&1u);
     }
     threadgroup_barrier(RESIDUAL_MEMORY);
     for(int level=0;level<nl;level++) {
       int no=meta[lo+level*2],nn=meta[lo+level*2+1];
       #if COOPERATIVE_TERMS
       for(int base=0;base<nn;base+=nt/NODE_LANES) {
         int group=tid/NODE_LANES,node_lane=tid%NODE_LANES;
         int n=base+group,to=0,terms=0,out=0;
         if(n<nn) {
           int node=no+3*n;
           to=meta[node];terms=meta[node+1];out=meta[node+2];
         }
         for(int t=node_lane;t<terms;t+=NODE_LANES) {
           int term=to+5*t;
           int ao=meta[term],na=meta[term+1],bo=meta[term+2],nb=meta[term+3];
           float av=0.0f,bv=0.0f;
           for(int k=0;k<na;k++) av+=weights[meta[ao+2*k+1]]*x[meta[ao+2*k]];
           for(int k=0;k<nb;k++) bv+=weights[meta[bo+2*k+1]]*x[meta[bo+2*k]];
           terms_buffer[group*64+t]=weights[meta[term+4]]*av*max(bv,0.0f);
         }
         simdgroup_barrier(mem_flags::mem_threadgroup);
         if(n<nn && node_lane==0) {
           // Preserve the original FP32 term accumulation order exactly.
           float acc=0.0f;
           for(int t=0;t<terms;t++) acc+=terms_buffer[group*64+t];
           x[out]+=acc;
         }
         simdgroup_barrier(mem_flags::mem_threadgroup);
       }
       #else
       for(int n=tid;n<nn;n+=nt) {
         int node=no+3*n,to=meta[node],terms=meta[node+1],out=meta[node+2];
         float acc=0.0f;
         for(int t=0;t<terms;t++) {
           int term=to+5*t;
           int ao=meta[term],na=meta[term+1],bo=meta[term+2],nb=meta[term+3];
           float av=0.0f,bv=0.0f;
           for(int k=0;k<na;k++) av+=weights[meta[ao+2*k+1]]*x[meta[ao+2*k]];
           for(int k=0;k<nb;k++) bv+=weights[meta[bo+2*k+1]]*x[meta[bo+2*k]];
           acc+=weights[meta[term+4]]*av*max(bv,0.0f);
         }
         x[out]+=acc;
       }
       #endif
       threadgroup_barrier(RESIDUAL_MEMORY);
     }
     if(tid==0) {
       uint word=0;
       for(int bit=0;bit<nr;bit++) {
         float value=x[meta[ro+bit]];
         if(value!=0.0f && value!=1.0f) {ctx[4]=5;ctx[9]=1;}
         if(value==1.0f) word|=(1u<<uint(bit));
       }
       regs[d]=as_type<int>(word);valid[d]=1;
     }
   } else if(op==102) {
     for(int i=tid;i<cfg[4];i+=nt) {if(dirty[i]) state[i]=pending[i];dirty[i]=0;}
     for(int i=tid;i<cfg[5]*stride;i+=nt) objects[i]=shadow[i];
     threadgroup_barrier(mem_flags::mem_device);
     if(tid==0 && ctx[12]) {ctx[5]=102;ctx[12]=0;}
   } else if(tid==0) {
     if(op==100) regs[d]=state[a];
     else if(op==101) {pending[d]=regs[a];dirty[d]=1;}
     else if(op==103) ctx[0]=regs[d]!=0?a:b;
     else if(op==104) ctx[0]=d;
     else if(op==105) {regs[d]=ctx[2]<cfg[2]?input[ctx[2]++]:-1;}
     else if(op==106) {
       if(ctx[3]>=cfg[3]) {ctx[4]=4;ctx[9]=1;}
       else output[ctx[3]++]=regs[d];
     } else if(op==107) {
       bool changed=ctx[12]!=0;
       for(int i=0;i<cfg[4];i++) changed=changed || dirty[i]!=0;
       for(int i=0;i<cfg[5]*stride;i++) changed=changed || objects[i]!=shadow[i];
       if(changed) ctx[4]=2;
       ctx[9]=1;
     } else if(op==111) {
       int kind=regs[a],extent=regs[b],slot=-1;
       if(kind==2) {
         if(extent==-1) {
           for(int k=0;k<cfg[7];k++) {
             bool bound=false;
             for(int s=0;s<cfg[5];s++) bound=bound || (shadow[s*stride+1]==2 && shadow[s*stride+2]==k);
             if(!bound) {extent=k;break;}
           }
         }
         for(int s=0;s<cfg[5];s++) if(shadow[s*stride+1]==2 && shadow[s*stride+2]==extent) slot=-2;
       }
       if(!((kind==1 && extent>0 && extent<=cfg[6]) || (kind==2 && extent>=0 && extent<cfg[7]))) {
         ctx[4]=(kind==2 && extent==-1)?9:11;ctx[9]=1;
       } else {
         if(slot!=-2) for(int s=0;s<cfg[5];s++) if(shadow[s*stride+1]==0 && shadow[s*stride]<8388607) {slot=s;break;}
         if(slot<0) {ctx[4]=9;ctx[9]=1;}
         else {
           int gen=shadow[slot*stride]+1;
           shadow[slot*stride]=gen;shadow[slot*stride+1]=kind;shadow[slot*stride+2]=extent;
           for(int i=0;i<cfg[6];i++) shadow[slot*stride+3+i]=0;
           regs[d]=gen*256+slot;
         }
       }
     } else if(op>=112 && op<=116) {
       int handle=regs[op==113?a:d],slot=handle&255,gen=handle>>8;
       if(handle<=0 || slot>=cfg[5] || gen<=0 || shadow[slot*stride]!=gen || shadow[slot*stride+1]==0) {ctx[4]=10;ctx[9]=1;}
       else {
         int base=slot*stride,kind=shadow[base+1],extent=shadow[base+2];
         if(op==112) shadow[base+1]=0;
         else if(op==113 || op==114) {
           int cell=regs[op==113?b:a];
           if(kind!=1 || cell<0 || cell>=extent) {ctx[4]=11;ctx[9]=1;}
           else if(op==113) regs[d]=objects[base]==gen?objects[base+3+cell]:0;
           else shadow[base+3+cell]=regs[b];
         } else if(kind!=2) {ctx[4]=11;ctx[9]=1;}
         else {ctx[5]=op;ctx[6]=extent;}
       }
     } else if(op==119) {
       int best=-1,rank=-1;
       for(int s=0;s<cfg[5];s++) if(shadow[s*stride+1]==2) {
         int k=shadow[s*stride+2],r=ranks[k];
         if(r>rank) {rank=r;best=s;}
       }
       if(best<0) {ctx[4]=10;ctx[9]=1;}
       else regs[d]=shadow[best*stride]*256+best;
     } else if(op==108) {ctx[5]=108;ctx[6]=regs[d];}
     else if(op==109) {ctx[5]=109;}
     else if(op==110) {ctx[5]=110;ctx[6]=regs[a];ctx[7]=regs[b];ctx[8]=d;}
     else {ctx[4]=11;ctx[9]=1;}
   }
   if(tid==0 && !ctx[9] && (op==100 || op==105 || op==111 || op==113 || op==119)) valid[d]=1;
   threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
   if(tid==0) v[0]=(ctx[9] || ctx[5])?1:0;
   threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
   if(v[0]) break;
 }
}
