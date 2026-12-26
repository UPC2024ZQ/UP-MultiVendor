// Load, compute and store occupy separate slots until the iteration barrier.
template<int op>
__mlu_global__ void detr_i(const float *x,const float *other,const float *scale,
 const float *bias,float *y,float *skip_grad,int size,int c,int plane,float prob) {
 constexpr int B=8192;
 __nram__ float a[3][B],b[3][B],u[B],zero[B],s[2048],h[2048];
 __memcpy(s,scale,c*4,GDRAM2NRAM);
 if(op==0) __memcpy(h,bias,c*4,GDRAM2NRAM);
 __bang_write_value(zero,B,0.f);
 const int chunks=plane?(plane+B-1)/B:0;
 const int count=plane?size/plane*chunks:(size+B-1)/B;
 int addr[3],len[3],channel[3];
 int load=0,calc=2,store=1;
 for(int k=taskId;k<count+2*taskDim;k+=taskDim){
  if(k>=2*taskDim){
   __memcpy_async(y+addr[store],a[store],len[store]*4,NRAM2GDRAM);
   if(skip_grad) __memcpy_async(skip_grad+addr[store],b[store],len[store]*4,NRAM2GDRAM);
  }
  if(k<count){
   int row=plane?k/chunks:0, off=plane?(k%chunks)*B:k*B;
   int i=row*plane+off, rem=(plane?plane:size)-off;
   int n=rem<B?rem:B;
   addr[load]=i;len[load]=n;channel[load]=row%c;
   __memcpy_async(a[load],x+i,n*4,GDRAM2NRAM);
   if(other) __memcpy_async(b[load],other+i,n*4,GDRAM2NRAM);
  }
  if(k>=taskDim && k<count+taskDim){
   int m=(len[calc]+63)/64*64, j=channel[calc];
   float *v=a[calc], *r=b[calc];
   if(op==0){
    if(plane){
     __bang_mul_scalar(v,v,s[j],m);
     __bang_add_scalar(v,v,h[j],m);
    }else{
     __bang_cycle_mul(v,v,s,m,c);
     __bang_cycle_add(v,v,h,m,c);
    }
    if(other) __bang_add(v,v,r,m);
    __bang_maximum(v,v,zero,m);
   }else{
    __bang_lt(u,zero,r,m);
    __bang_mul(r,v,u,m);
    if(plane) __bang_mul_scalar(v,r,s[j],m);
    else __bang_cycle_mul(v,r,s,m,c);
   }
  }
  __sync();
  int tmp=store;store=calc;calc=load;load=tmp;
 }
}
