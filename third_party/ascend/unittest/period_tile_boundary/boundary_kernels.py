import triton
import triton.language as tl

@triton.jit
def rectangles(X,Y,D:tl.constexpr,S:tl.constexpr,K:tl.constexpr,ROWS:tl.constexpr,T:tl.constexpr,
               KIND:tl.constexpr,VALID_R:tl.constexpr,LOW_C:tl.constexpr,VALID_C:tl.constexpr,
               MASK_CAP:tl.constexpr,OTHER:tl.constexpr,BITS:tl.constexpr,STORE:tl.constexpr):
 r=tl.arange(0,ROWS)[:,None]
 c=tl.arange(0,T)[None,:]
 if BITS==64:
  r=r.to(tl.int64);c=c.to(tl.int64)
 x=r*D+S+c*K
 q=x//D
 rem=x%D
 if KIND==0: addr=q*256+c
 else: addr=r*256+rem
 mask=(r<VALID_R)&(c>=LOW_C)&(c<VALID_C)&(rem<MASK_CAP)
 if STORE:
  value=(r*T+c).to(tl.float32)+3
  tl.store(Y+addr,value,mask)
 else:
  if OTHER==0: other=7.
  elif OTHER==1: other=float('nan')
  else: other=(r*T+c).to(tl.float32)*-1.-17.
  value=tl.load(X+addr,mask,other=other)
  tl.store(Y+r*T+c,value)
