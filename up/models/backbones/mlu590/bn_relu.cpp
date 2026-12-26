#include <cnnl.h>
#include <cnrt.h>
#include <algorithm>
#define CHECK(expr) do{auto status=(expr);if(status!=CNNL_STATUS_SUCCESS)return __LINE__*100+int(status);}while(0)
struct Op {
 cnnlHandle_t h;
 cnnlTensorDescriptor_t x,v;
 cnnlActivationDescriptor_t a;
 size_t f,b;
};
extern "C" int init(Op **out,int n,int c,int r,int s,cnrtQueue_t stream,size_t *bytes){
 Op *p=new Op{}; *out=p;
 CHECK(cnnlCreate(&p->h));
 CHECK(cnnlSetQueue(p->h,stream));
 CHECK(cnnlCreateTensorDescriptor(&p->x));
 CHECK(cnnlCreateTensorDescriptor(&p->v));
 int dims[]={n,r,s,c};
 CHECK(cnnlSetTensorDescriptor(p->x,CNNL_LAYOUT_NHWC,CNNL_DTYPE_FLOAT,4,dims));
 CHECK(cnnlSetTensorDescriptor(p->v,CNNL_LAYOUT_ARRAY,CNNL_DTYPE_FLOAT,1,&c));
 CHECK(cnnlCreateActivationDescriptor(&p->a));
 auto mode=CNNL_ACTIVATION_RELU;
 CHECK(cnnlSetActivationDescAttr(p->a,CNNL_ACTIVATION_MODE,&mode,sizeof(mode)));
 CHECK(cnnlGetBatchNormForwardWorkspaceSize(p->h,p->x,&p->f));
 CHECK(cnnlGetBatchNormBackwardWorkspaceSize(p->h,p->x,&p->b));
 *bytes=std::max(p->f,p->b);
 return 0;
}
extern "C" int fw(Op*p,void*x,void*w,void*b,void*m,void*v,void*y,void*mean,void*inv,void*ws,float eps,float mom){
 CHECK(cnnlBatchNormForwardTraining_v2(p->h,p->a,CNNL_BATCHNORM_SPATIAL,CNNL_BATCHNORM_OPS_BN_ACTIVATION,
 nullptr,nullptr,p->x,x,nullptr,nullptr,p->v,w,b,m,v,eps,mom,p->x,y,mean,inv,ws,p->f,nullptr,0));
 return 0;
}
extern "C" int bw(Op*p,void*x,void*w,void*y,void*dy,void*mean,void*inv,void*dx,void*dw,void*db,void*ws,float eps){
 CHECK(cnnlBatchNormBackward_v2(p->h,p->a,CNNL_BATCHNORM_SPATIAL,CNNL_BATCHNORM_OPS_BN_ACTIVATION,
 nullptr,nullptr,nullptr,nullptr,p->x,x,p->x,y,p->x,dy,p->v,w,nullptr,mean,inv,eps,nullptr,nullptr,p->x,dx,dw,db,ws,p->b,nullptr,0));
 return 0;
}
extern "C" void release(Op*p){
 cnnlDestroyActivationDescriptor(p->a);
 cnnlDestroyTensorDescriptor(p->v);
 cnnlDestroyTensorDescriptor(p->x);
 cnnlDestroy(p->h);
 delete p;
}
