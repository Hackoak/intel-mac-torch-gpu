import re,json,pathlib
s=json.load(open(pathlib.Path(__file__).parent/'compat_sigs.json'))
names=list(s)
def fn(i,args,body,check='',ret='S'):
 n=names[i]
 sig=s[n].split(', ')
 if args:
  assert len(sig)==len(args.split()),(i,sig,args)
  sig=[re.sub(r'\w+(\[\])?$',lambda m:name+(m[1] or ''),a) for a,name in zip(sig,args.split())]
 print(ret,'cudnn'+n+'('+','.join(sig)+'){')
 if check:print('if('+ '||'.join('!'+x for x in check.split())+')return recordError(bad);')
 print(body+'\n}')
print('''// Additional entry points for the pinned cuDNN C interface.
namespace {
Shape logical(X x){return valid(x->quantized)?x->quantized:static_cast<Shape>(*x);}
size_t byteCount(Shape x){return size_t(x.n)*x.c*x.h*x.w*(x.type==CUDNN_DATA_INT8?1:x.type==CUDNN_DATA_FLOAT?4:2);}
bool nanPolicy(cudnnNanPropagation_t n){return n==CUDNN_PROPAGATE_NAN||n==CUDNN_NOT_PROPAGATE_NAN;}
size_t elements(Shape x){return size_t(x.n)*x.c*x.h*x.w;}
}
struct cudnnLRNStruct{unsigned n=5; double alpha=1e-4,beta=.75,k=2;};
struct cudnnOpTensorStruct{cudnnOpTensorOp_t op{};cudnnNanPropagation_t nan{};bool ready=false;};
struct cudnnReduceTensorStruct{cudnnReduceTensorOp_t op{};cudnnNanPropagation_t nan{};bool ready=false;cudnnReduceTensorIndices_t idx{};};
struct cudnnTensorTransformStruct{int before[4]{},after[4]{};cudnnFoldingDirection_t dir{};bool ready=false;};
extern "C" {''')
for n in ['LRN','OpTensor','ReduceTensor','TensorTransform']: print(f'DESCRIPTOR({n},cudnn{n}Descriptor_t)')
for i in [5,8,76,94]:fn(i,'','return cudnnGetVersion()==tinydnn_version::number?ok:recordError(CUDNN_STATUS_VERSION_MISMATCH);')
fn(19,'c ph pw sh sw dh dw m t','*ph=c->ph;*pw=c->pw;*sh=c->sh;*sw=c->sw;*dh=c->dh;*dw=c->dw;*m=c->flip?CUDNN_CONVOLUTION:CUDNN_CROSS_CORRELATION;*t=CUDNN_DATA_FLOAT;return ok;','c c->sh ph pw sh sw dh dw m t')
fn(20,'c g','*g=c->groups;return ok;','c g')
fn(21,'c m','*m=CUDNN_DEFAULT_MATH;return ok;','c m')
fn(22,'c req n p s d m t','if(req<2)return recordError(bad); *n=2;return cudnnGetConvolution2dDescriptor(c,p,p+1,s,s+1,d,d+1,m,t);','n p s d')
fn(23,'c x w n a','if(n!=4)return recordError(bad);return cudnnGetConvolution2dForwardOutputDim(c,x,w,a,a+1,a+2,a+3);','a')
fn(24,'c t','*t=c->reorder;return ok;','c t')
fn(31,'c t','if(t!=CUDNN_DEFAULT_REORDER&&t!=CUDNN_NO_REORDER)return recordError(bad);c->reorder=t;return ok;','c')
for i in [15,16,17]:
 fn(i,'h a b c d n count perf','return cudnnGet'+names[i][4:]+'_v7(h,a,b,c,d,n,count,perf);')
fn(49,'a m n c','*m=a->mode;*n=a->nan;*c=a->coef;return ok;','a a->ready m n c')
fn(50,'a b','*b=a->swish;return ok;','a b')
fn(80,'a b','if(!std::isfinite(b))return recordError(bad);a->swish=b;return ok;','a')
fn(51,'d h p s seed','if(d->prob<0)return recordError(bad);*p=d->prob;*s=d->state;*seed=d->seed;return ok;','d h p s seed')
fn(52,'x t f n c h w','*t=x->type;*f=CUDNN_TENSOR_NCHW;*n=x->n;*c=x->c;*h=x->h;*w=x->w;return ok;','x valid(*x) t f n c h w')
fn(53,'x bytes','*bytes=byteCount(*x);return ok;','x valid(*x) bytes')
fn(67,'x bytes','if(x->vol[0]){size_t v=4;for(int i=0;i<5;i++)v*=x->vol[i];*bytes=v;return ok;}if(!valid(logical(x)))return recordError(bad);*bytes=byteCount(logical(x));return ok;','x bytes')
fn(66,'x t n c h w sn sc sh sw','int d[4],s[4],rank;auto r=cudnnGetTensorNdDescriptor(x,4,t,&rank,d,s);if(r!=ok)return r;if(rank!=4)return recordError(bad);*n=d[0];*c=d[1];*h=d[2];*w=d[3];*sn=s[0];*sc=s[1];*sh=s[2];*sw=s[3];return ok;','n c h w sn sc sh sw')
fn(86,'x t n c h w sn sc sh sw','int d[]={n,c,h,w},s[]={sn,sc,sh,sw};return cudnnSetTensorNdDescriptor(x,t,4,d,s);')
fn(87,'x f t n d','if(n==4)return cudnnSetTensor4dDescriptor(x,f,t,d[0],d[1],d[2],d[3]);if(f!=CUDNN_TENSOR_NCHW||n<3||n>5)return recordError(no); int s[5],v=1;for(int i=n-1;i>=0;--i){if(d[i]<1||v>INT_MAX/d[i])return recordError(bad);s[i]=v;v*=d[i];}return cudnnSetTensorNdDescriptor(x,t,n,d,s);','x d')
fn(59,'p m nan kh kw ph pw sh sw','if(p->kd)return recordError(bad);*m=p->mode;*nan=CUDNN_NOT_PROPAGATE_NAN;*kh=p->kh;*kw=p->kw;*ph=p->ph;*pw=p->pw;*sh=p->sh;*sw=p->sw;return ok;','p p->kh m nan kh kw ph pw sh sw')
fn(60,'p x n c h w','if(p->kd)return recordError(bad);Shape a=logical(x);if(!valid(a))return recordError(bad);auto dim=[](int i,int pad,int k,int s){auto v=1LL*i+2LL*pad-k;return v<0||v/s>=INT_MAX?0:int(v/s+1);};*n=a.n;*c=a.c;*h=dim(a.h,p->ph,p->kh,p->sh);*w=dim(a.w,p->pw,p->kw,p->sw);return *h&&*w?ok:recordError(bad);','p p->kh x n c h w')
fn(61,'p req m nan n k pad s','if(p->kd){if(req<3)return recordError(bad);*n=3;*m=p->mode;*nan=CUDNN_NOT_PROPAGATE_NAN;int a[]={p->kd,p->kh,p->kw},b[]={p->pd,p->ph,p->pw},c[]={p->sd,p->sh,p->sw};std::copy_n(a,3,k);std::copy_n(b,3,pad);std::copy_n(c,3,s);return ok;}if(req<2)return recordError(bad);*n=2;return cudnnGetPooling2dDescriptor(p,m,nan,k,k+1,pad,pad+1,s,s+1);','k pad s n')
fn(62,'p x n d','if(p->kd){if(n!=5||!x->vol[0]||!pool3dDims(*p,x->vol,d))return recordError(bad);return ok;}if(n!=4)return recordError(bad);return cudnnGetPooling2dForwardOutputDim(p,x,d,d+1,d+2,d+3);','d')
fn(83,'p m nan n k pad s','if(n==2)return cudnnSetPooling2dDescriptor(p,m,nan,k[0],k[1],pad[0],pad[1],s[0],s[1]);if(n!=3)return recordError(no);if(!p||k[0]<=0||s[0]<=0||pad[0]<0||pad[0]>=k[0])return recordError(bad);auto r=cudnnSetPooling2dDescriptor(p,m,nan,k[1],k[2],pad[1],pad[2],s[1],s[2]);if(r!=ok)return r;p->kd=k[0];p->pd=pad[0];p->sd=s[0];return ok;','k pad s')
fn(41,'y x m','if(m!=CUDNN_BATCHNORM_PER_ACTIVATION&&m!=CUDNN_BATCHNORM_SPATIAL&&m!=CUDNN_BATCHNORM_SPATIAL_PERSISTENT)return recordError(bad);bool spatial=m!=CUDNN_BATCHNORM_PER_ACTIVATION;return cudnnSetTensor4dDescriptor(y,CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,1,x->c,spatial?1:x->h,spatial?1:x->w);','x valid(*x)')
fn(42,'y z x m groups','if(groups!=1||(m!=CUDNN_NORM_PER_CHANNEL&&m!=CUDNN_NORM_PER_ACTIVATION))return recordError(no);auto r=cudnnDeriveBNTensorDescriptor(y,x,m==CUDNN_NORM_PER_CHANNEL?CUDNN_BATCHNORM_SPATIAL:CUDNN_BATCHNORM_PER_ACTIVATION);if(r==ok)*z=*y;return r;','z')
fn(54,'d n a b k','*n=d->n;*a=d->alpha;*b=d->beta;*k=d->k;return ok;','d n a b k')
fn(81,'d n a b k','if(n<1||n>16||!(k>=CUDNN_LRN_MIN_K)||!(b>=CUDNN_LRN_MIN_BETA)||!std::isfinite(a))return recordError(bad);*d={n,a,b,k};return ok;','d')
fn(58,'d op t nan','*op=d->op;*t=CUDNN_DATA_FLOAT;*nan=d->nan;return ok;','d d->ready op t nan')
fn(82,'d op t nan','if(t!=CUDNN_DATA_FLOAT||op<0||op>CUDNN_OP_TENSOR_NOT)return recordError(no);*d={op,nan,true};return ok;','d nanPolicy(nan)')
fn(63,'d op t nan idx it','*op=d->op;*t=CUDNN_DATA_FLOAT;*nan=d->nan;*idx=d->idx;*it=CUDNN_32BIT_INDICES;return ok;','d d->ready op t nan idx it')
fn(84,'d op t nan idx it','if(idx!=CUDNN_REDUCE_TENSOR_NO_INDICES&&idx!=CUDNN_REDUCE_TENSOR_FLATTENED_INDICES)return recordError(bad);if(t!=CUDNN_DATA_FLOAT||op<0||op>CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS||it!=CUDNN_32BIT_INDICES||(idx&&op!=CUDNN_REDUCE_TENSOR_MIN&&op!=CUDNN_REDUCE_TENSOR_MAX))return recordError(no);*d={op,nan,true,idx};return ok;','d nanPolicy(nan)')
for i in [101,102,103,104]:
 fn(i,['d t','d t m g','d t m g l','d t m g l'][i-101],'*t=CUDNN_DATA_FLOAT;'+('' if i==101 else '*m=CUDNN_LOSS_NORMALIZATION_SOFTMAX;*g=d->skip?'+('CUDNN_CTC_SKIP_OOB_GRADIENTS:CUDNN_CTC_ZERO_OOB_GRADIENTS;' if i==104 else 'CUDNN_PROPAGATE_NAN:CUDNN_NOT_PROPAGATE_NAN;'))+('*l=d->limit;' if i>=103 else '')+'return ok;','d d->limit t'+(' m g' if i>101 else '')+(' l' if i>=103 else ''))
fn(107,'d t layout steps batch width req lengths pad','if(req<0||(req&&!lengths))return recordError(bad);*t=CUDNN_DATA_FLOAT;*layout=cudnnRNNDataLayout_t(d->layout);*steps=d->steps;*batch=d->batch;*width=d->width;if(req)std::copy_n(d->lengths.data(),std::min(req,d->batch),lengths);if(pad)*(float*)pad=d->padding;return ok;','d d->steps t layout steps batch width')
fn(108,'r a m b dir in t prec math i h proj layers drop flags','*a=cudnnRNNAlgo_t(r->algo);*m=cudnnRNNMode_t(r->mode);*b=CUDNN_RNN_DOUBLE_BIAS;*dir=r->dirs==2?CUDNN_BIDIRECTIONAL:CUDNN_UNIDIRECTIONAL;*in=CUDNN_LINEAR_INPUT;*t=*prec=CUDNN_DATA_FLOAT;*math=r->math;*i=r->input;*h=r->hidden;*proj=r->proj;*layers=r->layers;*drop=r->drop;*flags=r->flags;return ok;','r r->input a m b dir in t prec math i h proj layers drop flags')
print('}')
print('''namespace {
using E=Element;
bool expands(Shape a,Shape b){
return (a.n==1||a.n==b.n)&&(a.c==1||a.c==b.c)&&(a.h==1||a.h==b.h)&&(a.w==1||a.w==b.w);
}
S runElement(H h,ElementArgs p){
 if(!h||!valid(p.x)||!valid(p.y)||!p.dst||(!p.src&&p.op!=E::Fill))return recordError(bad);
 if(p.x.type!=CUDNN_DATA_FLOAT||p.y.type!=CUDNN_DATA_FLOAT)return recordError(no);
 if(p.src==p.dst&&(p.op==E::Softmax||p.op==E::SoftmaxGrad||p.op==E::Pool||p.op==E::PoolGrad||p.op==E::LRN||p.op==E::LRNGrad||p.op==E::Div||p.op==E::DivGrad||p.op==E::Pad||p.op==E::Columns||!same(p.x,p.y)))return recordError(no);
 if(p.rhs==p.dst&&p.rhs&&(p.op!=E::ActivationGrad&&(p.op!=E::Binary||!same(p.b,p.y))))return recordError(no);
 return recordError(elementLaunch(h->stream,p));
}
bool normMode(cudnnNormMode_t m,cudnnNormOps_t o,cudnnNormAlgo_t a,int g){
 return (m==CUDNN_NORM_PER_CHANNEL||m==CUDNN_NORM_PER_ACTIVATION)&&g==1&&a==CUDNN_NORM_ALGO_STANDARD&&o>=0&&o<=CUDNN_NORM_OPS_NORM_ADD_ACTIVATION;
}
}
extern "C"{''')
fn(85,'h x dst a','return runElement(h,{E::Fill,*x,*x,{},nullptr,nullptr,(float*)dst,1,0,0,scalar(a)});','x a')
fn(79,'h x dst a','return runElement(h,{E::Scale,*x,*x,{},(float*)dst,nullptr,(float*)dst,scalar(a),0});','x a')
for i in (36,92):
 fn(i,'h a x src b y dst','if(!'+('expands' if i==36 else 'same')+'(*x,*y))return recordError(bad);return runElement(h,{E::Copy,*x,*y,{},(const float*)src,nullptr,(float*)dst,scalar(a),scalar(b)});','x y a b')
fn(75,'h d a x src b z rhs beta y dst','''bool unary=d->op==CUDNN_OP_TENSOR_SQRT||d->op==CUDNN_OP_TENSOR_NOT;
 if(!unary&&(!b||!z||!rhs||!valid(*z)||z->type!=CUDNN_DATA_FLOAT||!expands(*z,*y)))return recordError(bad);
 return runElement(h,{E::Binary,*x,*y,unary?Shape{}:Shape(*z),(const float*)src,unary?nullptr:(const float*)rhs,(float*)dst,1,scalar(beta),d->op,unary?0:scalar(b),scalar(a),0,d->nan==CUDNN_PROPAGATE_NAN});''','d d->ready a beta x y same(*x,*y)')
for i in [64,65]:
 fn(i,'h d x y bytes','if(x->type!=CUDNN_DATA_FLOAT||y->type!=x->type)return recordError(no);*bytes='+('d->idx?elements(*y)*4:0' if i==64 else '0')+';return ok;','h d d->ready x y valid(*x) valid(*y) expands(*y,*x) bytes')
fn(78,'h d idx ni ws nw a x src b y dst','size_t bytes;auto status=cudnnGetReductionWorkspaceSize(h,d,x,y,&bytes);if(status!=ok)return status;if(d->idx&&(!idx||ni<elements(*y)*4))return recordError(bad);ElementArgs q{E::Reduce,*x,*y,{},(const float*)src,nullptr,(float*)dst,scalar(a),scalar(b),d->op,1,0,0,d->nan==CUDNN_PROPAGATE_NAN};if(d->idx)q.indices=(unsigned*)idx;return runElement(h,q);','a b')
for i,kind in [(34,'ActivationGrad'),(35,'Activation'),(89,'SoftmaxGrad'),(90,'Softmax'),(70,'LRNGrad'),(71,'LRN'),(47,'DivGrad'),(48,'Div')]:
 grad=kind.endswith('Grad')
 check='a b x y same(*x,*y)'
 if kind.startswith('Soft'):
  args='h algo mode a x src '+('dy rhs ' if grad else '')+'b y dst'
  check+= ' dy same(*dy,*x) rhs' if grad else ''
  pre='if(algo<0||algo>2||mode<0||mode>1)return recordError(bad);'
  fields='algo,float(mode)'
 else:
  check+=' d'
  if kind.startswith('Div'):
   args='h d mode a x src means '+('rhs ' if grad else '')+'tmp tmp2 b y dst'+(' dm' if grad else '')
   if grad:check+=' rhs'
  else:
   args='h d '+('mode ' if kind.startswith('LRN') else '')+'a '+('out value dy rhs ' if grad else '')+'x src b y dst'
   if grad:check+=' out value dy same(*dy,*x) same(*out,*x) rhs'
  if kind.startswith('Activation'):
   check+=' d->ready'
   pre=''
   fields='d->mode,d->mode==CUDNN_ACTIVATION_SWISH?float(d->swish):1.f,float(d->coef),0,d->nan==CUDNN_PROPAGATE_NAN'
  else:
   pre='if(mode!=0)return recordError(no);'
   fields='int(d->n),float(d->alpha/d->n'+('/d->n' if kind.startswith('Div') else '')+'),float(d->k),float(d->beta)'
 fn(i,args,pre+'ElementArgs p{E::'+kind+',*x,*y,{},(const float*)src,'+('(const float*)rhs' if grad else 'nullptr')+',(float*)dst,scalar(a),scalar(b),'+fields+'};'+('p.means=(const float*)means; if(means&&means==dst)return recordError(no);'+('p.dm=(float*)dm;if(dm&&(dm==dst||dm==means||dm==src||dm==rhs))return recordError(bad);' if grad else '') if kind.startswith('Div') else '')+'return runElement(h,p);',check)
fn(77,'h p a y out dy rhs x src b dx dst','if(p->kd||x->vol[0]){int o[5];if(!h||!p->kd||!x->vol[0]||!pool3dDims(*p,x->vol,o)||!std::equal(o,o+5,y->vol)||!std::equal(x->vol,x->vol+5,dx->vol)||!std::equal(y->vol,y->vol+5,dy->vol))return recordError(bad);return recordError(pool3dLaunch(h->stream,*p,x->vol,y->vol,(const float*)src,nullptr,(const float*)rhs,(float*)dst,scalar(a),scalar(b),true));}int n,c,r,s;if(cudnnGetPooling2dForwardOutputDim(p,x,&n,&c,&r,&s)!=ok||!same(*y,{n,c,r,s,x->type}))return recordError(bad);ElementArgs q{E::PoolGrad,*y,*x,{},(const float*)src,(const float*)rhs,(float*)dst,scalar(a),scalar(b)};q.window=*p;return runElement(h,q);','p a b x y dx dy out rhs same(*x,*dx) same(*y,*dy)')
fn(28,'h x src w c dst','''int n,k,r,s;auto status=cudnnGetConvolution2dForwardOutputDim(c,x,w,&n,&k,&r,&s);if(status!=ok)return status;
if(x->c>INT_MAX/w->h/w->w)return recordError(no);
ElementArgs q{E::Columns,*x,{n,x->c*w->h*w->w,r,s,x->type},{},(const float*)src,nullptr,(float*)dst,1,0};
q.window={w->h,w->w,c->ph,c->pw,c->sh,c->sw};q.pad[0]=c->dh;q.pad[1]=c->dw;q.mode=c->flip;return runElement(h,q);''')
fn(88,'d n f before after fold dir','''if(n!=4||f!=CUDNN_TENSOR_NCHW||(dir!=CUDNN_TRANSFORM_FOLD&&dir!=CUDNN_TRANSFORM_UNFOLD))return recordError(no);
cudnnTensorTransformStruct next{};
for(int i=0;i<4;i++){if(fold&&fold[i]!=1)return recordError(no);next.before[i]=before?before[i]:0;next.after[i]=after?after[i]:0;}
next.ready=true;next.dir=dir;*d=next;return ok;''','d')
fn(68,'d n f before after fold dir','if(n<4)return recordError(bad);*f=CUDNN_TENSOR_NCHW;*dir=d->dir;std::copy_n(d->before,4,before);std::copy_n(d->after,4,after);std::fill_n(fold,4,1);return ok;','d d->ready f before after fold dir')
fn(69,'d x y bytes','int dims[]={x->n,x->c,x->h,x->w};for(int i=0;i<4;i++){long long v=1LL*dims[i]+d->before[i]+d->after[i];if(v<1||v>INT_MAX||d->before[i]<-dims[i]||d->after[i]<-dims[i])return recordError(bad);dims[i]=v;}auto r=cudnnSetTensorNdDescriptorEx(y,CUDNN_TENSOR_NCHW,x->type,4,dims);return r==ok?cudnnGetTensorSizeInBytes(y,bytes):r;','d d->ready x valid(*x) y bytes')
fn(93,'h d a x src b y dst','cudnnTensorStruct expected;size_t bytes;auto status=cudnnInitTransformDest(d,x,&expected,&bytes);if(status!=ok)return status;if(!same(expected,*y))return recordError(bad);ElementArgs p{E::Pad,*x,*y,{},(const float*)src,nullptr,(float*)dst,scalar(a),scalar(b)};std::copy_n(d->before,4,p.pad);return runElement(h,p);','a b y')
fn(91,'h d a x src b y dst','cudnnTensorStruct u{*x},v{*y};return cudnnTransformTensorEx(h,d,a,&u,src,b,&v,dst);','x y')
for i,args,target,params in [
 (55,'x y dy dz dx p act mv bytes g','GetBatchNormalizationBackwardExWorkspaceSize','x,y,dy,dz,dx,p,act,bytes'),
 (56,'x z y p act mv bytes g','GetBatchNormalizationForwardTrainingExWorkspaceSize','x,z,y,p,act,bytes'),
 (57,'act x bytes g','GetBatchNormalizationTrainingExReserveSpaceSize','act,x,bytes'),
 (72,'a b pa pb x src y out dy grad dz res dx dst p scale bias ds db eps mv sm si act work nw save ns g','BatchNormalizationBackwardEx','a,b,pa,pb,x,src,y,out,dy,grad,dz,res,dx,dst,p,scale,bias,ds,db,eps,sm,si,act,work,nw,save,ns'),
 (73,'a b x src p scale bias mv mean var z res act y dst eps g','BatchNormalizationForwardInference','a,b,x,src,y,dst,p,scale,bias,mean,var,eps'),
 (74,'a b x src p scale bias factor mv mean var eps sm si act z res y dst work nw save ns g','BatchNormalizationForwardTrainingEx','a,b,x,src,z,res,y,dst,p,scale,bias,factor,mean,var,eps,sm,si,act,work,nw,save,ns')]:
 fn(i,'h m o algo '+args,'if(!normMode(m,o,algo,g)'+('||o!=CUDNN_NORM_OPS_NORM' if i==73 else '')+')return recordError(no);return cudnn'+target+'(h,m==CUDNN_NORM_PER_CHANNEL?CUDNN_BATCHNORM_SPATIAL:CUDNN_BATCHNORM_PER_ACTIVATION,'+('' if i==73 else 'O(o),')+params+');','p mv same(*p,*mv)' if i!=57 else '')
print('}')
