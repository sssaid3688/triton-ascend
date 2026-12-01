// Project a purely broadcast memory access onto its single active axis,
// run the one-dimensional segmented rewrite transactionally, then restore the
// original shape. No speculative operations enter the caller on failure.
#include "TritonToStructured/SegmentLift.h"
#include "TritonToStructured/SegmentPlan.h"
#include "CoordinateProof.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"
#include <optional>
#include <type_traits>
#include <set>

using namespace mlir;
namespace TritonToStructured {
namespace {

bool projectableElementwise(Operation *op) {
  return isa<triton::AddPtrOp, arith::AddIOp, arith::SubIOp,
             arith::MulIOp, arith::DivSIOp, arith::RemSIOp,
             arith::CmpIOp, arith::AndIOp, arith::ExtSIOp,
             arith::IndexCastOp, arith::AddFOp, arith::SubFOp,
             arith::MulFOp, arith::ExtFOp, arith::TruncFOp>(op);
}

// A static affine coordinate along one named origin axis. Equal extents never
// imply equal axes: expand_dims and transpose carry the axis identity.
struct AxisAffine { int64_t start, step; };
Value affineAxis(PatternRewriter &b, Location loc, Type integer, int64_t length,
                 AxisAffine form) {
  auto type=RankedTensorType::get({length},integer);
  auto constant=[&](int64_t n)->Value {return b.create<arith::ConstantOp>(loc,
      DenseElementsAttr::get(type,b.getIntegerAttr(integer,n)));};
  if (!form.step) return constant(form.start);
  Value value=b.create<triton::MakeRangeOp>(loc,RankedTensorType::get({length},b.getI32Type()),0,length);
  if (integer.isInteger(64)) value=b.create<arith::ExtSIOp>(loc,type,value);
  if (form.step!=1) value=b.create<arith::MulIOp>(loc,value,constant(form.step));
  if (form.start) value=b.create<arith::AddIOp>(loc,value,constant(form.start));
  return value;
}
Value broadcastAxis(Value value, int axis, ArrayRef<int64_t> shape,
                    PatternRewriter &b, Location loc) {
  for (int i=0;i<(int)shape.size();++i)
    if (i!=axis) value=b.create<triton::ExpandDimsOp>(loc,value,i);
  auto type=RankedTensorType::get(shape,cast<RankedTensorType>(value.getType()).getElementType());
  if (type!=value.getType()) value=b.create<triton::BroadcastOp>(loc,type,value);
  return value;
}
// Compare two proven affine coordinates in the original integer width, then
// express the result on the local unit-stride lane axis. This avoids requiring
// downstream mask analysis to interpret scaled or i64 coordinate arithmetic.
Value compareAxis(PatternRewriter &b, Location loc, int64_t length,
                  AxisAffine lhs, AxisAffine rhs, arith::CmpIPredicate pred) {
  if (length<=0 || length>INT32_MAX) return {};
  auto test=[&](int64_t i)->std::optional<bool> {
    __int128 a=(__int128)lhs.start+(__int128)lhs.step*i;
    __int128 c=(__int128)rhs.start+(__int128)rhs.step*i;
    switch(pred) {
    case arith::CmpIPredicate::slt:return a<c;
    case arith::CmpIPredicate::sle:return a<=c;
    case arith::CmpIPredicate::sgt:return a>c;
    case arith::CmpIPredicate::sge:return a>=c;
    default:return {};
    }
  };
  auto first=test(0),last=test(length-1);
  if (!first || !last) return {};
  auto boolType=RankedTensorType::get({length},b.getI1Type());
  if (*first==*last) return b.create<arith::ConstantOp>(loc,
      DenseElementsAttr::get(boolType,b.getBoolAttr(*first)));
  int64_t lo=1,hi=length-1;
  while (lo<hi) {
    int64_t mid=lo+(hi-lo)/2;
    if (*test(mid)==*first) lo=mid+1;else hi=mid;
  }
  Value lane=affineAxis(b,loc,b.getI32Type(),length,{0,1});
  Value bound=affineAxis(b,loc,b.getI32Type(),length,{lo,0});
  return b.create<arith::CmpIOp>(loc,*first?arith::CmpIPredicate::slt:
      arith::CmpIPredicate::sge,lane,bound);
}
std::optional<AxisAffine> axisAffine(Value value, int axis, unsigned depth = 0) {
  if (!value || depth > 32) return {};
  if (auto n = coordinateProof::constant(value)) return AxisAffine{*n, 0};
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type) return {};
  if (auto range = value.getDefiningOp<triton::MakeRangeOp>()) {
    if (axis != 0) return {};
    return AxisAffine{range.getStart(), 1};
  }
  auto *op = value.getDefiningOp();
  if (auto expand = dyn_cast_or_null<triton::ExpandDimsOp>(op))
    return axisAffine(expand.getSrc(), axis == expand.getAxis() ? -1 :
                      axis - (axis > expand.getAxis()), depth+1);
  if (auto broadcast = dyn_cast_or_null<triton::BroadcastOp>(op)) {
    auto input = cast<RankedTensorType>(broadcast.getSrc().getType());
    return axisAffine(broadcast.getSrc(), axis < 0 || input.getDimSize(axis)==1 ? -1 : axis, depth+1);
  }
  if (auto trans = dyn_cast_or_null<triton::TransOp>(op))
    return axisAffine(trans.getSrc(), axis < 0 ? -1 : trans.getOrder()[axis], depth+1);
  if (isa_and_nonnull<arith::ExtSIOp, arith::IndexCastOp>(op)) {
    if (!coordinateProof::checkedRange(value)) return {};
    return axisAffine(op->getOperand(0), axis, depth+1);
  }
  if (!isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op)) return {};
  auto a=axisAffine(op->getOperand(0),axis,depth+1), b=axisAffine(op->getOperand(1),axis,depth+1);
  if (!a || !b || !coordinateProof::checkedRange(value)) return {};
  __int128 start, step;
  if (isa<arith::AddIOp, arith::SubIOp>(op)) {
    int sign=isa<arith::AddIOp>(op)?1:-1;
    start=(__int128)a->start+sign*(__int128)b->start;
    step=(__int128)a->step+sign*(__int128)b->step;
  } else {
    if (a->step && b->step) return {};
    start=(__int128)a->start*b->start;
    step=(__int128)a->step*b->start+(__int128)b->step*a->start;
  }
  if (start<INT64_MIN || start>INT64_MAX || step<INT64_MIN || step>INT64_MAX) return {};
  return AxisAffine{(int64_t)start,(int64_t)step};
}

struct RectangleCuts {
  SmallVector<std::set<int64_t>> cuts;
  unsigned visits=0;
  bool hasPartialPeriod=false;
  explicit RectangleCuts(ArrayRef<int64_t> shape) {
    for (auto extent:shape) cuts.push_back({0,extent});
  }
  bool collect(Value value, SmallVector<int> axes) {
    if (!value || ++visits>512) return false;
    auto type=dyn_cast<RankedTensorType>(value.getType());
    if (!type) return true;
    auto *op=value.getDefiningOp();
    if (!op) return true;
    if (isa<arith::DivSIOp,arith::RemSIOp>(op)) {
      auto d=coordinateProof::constant(op->getOperand(1));
      if (!d || *d<=0) return false;
      for (int axis=0;axis<type.getRank();++axis) {
        auto form=axisAffine(op->getOperand(0),axis);
        if (!form || form->start<0 || form->step<=0) continue;
        int64_t extent=type.getDimSize(axis);
        __int128 last=(__int128)form->start+(__int128)form->step*(extent-1);
        if (last>INT64_MAX) return false;
        int64_t firstPeriod=form->start / *d, lastPeriod=(int64_t)last / *d;
        int64_t period=*d/std::gcd(*d,form->step);
        if (lastPeriod>firstPeriod &&
            (form->start % *d != 0 || extent % period != 0))
          hasPartialPeriod=true;
        if (lastPeriod-firstPeriod>8) return false;
        for (int64_t q=firstPeriod+1;q<=lastPeriod;++q) {
          __int128 delta=(__int128)q * *d-form->start;
          int64_t at=(int64_t)((delta+form->step-1)/form->step);
          if (at>0 && at<extent) cuts[axes[axis]].insert(at);
        }
        break;
      }
    }
    if (auto expand=dyn_cast<triton::ExpandDimsOp>(op)) {
      axes.erase(axes.begin()+expand.getAxis());return collect(expand.getSrc(),axes);
    }
    if (auto trans=dyn_cast<triton::TransOp>(op)) {
      SmallVector<int> input(axes.size());
      for (unsigned i=0;i<axes.size();++i) input[trans.getOrder()[i]]=axes[i];
      return collect(trans.getSrc(),input);
    }
    if (isa<triton::SplatOp,triton::MakeRangeOp,arith::ConstantOp>(op)) return true;
    if (!isa<triton::BroadcastOp>(op) && !projectableElementwise(op)) return false;
    for (Value operand:op->getOperands()) if (!collect(operand,axes)) return false;
    return true;
  }
};

// Clone only the coordinate graph for one rectangle. Data/other tensors use
// extract_slice instead, so a producer or computation is never duplicated.
struct RectangleClone {
  ArrayRef<int64_t> original, offsets, sizes;
  PatternRewriter &b;
  llvm::DenseMap<std::pair<Value,unsigned>,Value> cache;
  unsigned visits=0;
  RectangleClone(ArrayRef<int64_t> original, ArrayRef<int64_t> offsets,
                 ArrayRef<int64_t> sizes, PatternRewriter &b)
      : original(original), offsets(offsets), sizes(sizes), b(b) {}
  Value clone(Value value, SmallVector<int> axes) {
    if (!value || ++visits>1024) return {};
    auto type=dyn_cast<RankedTensorType>(value.getType());
    if (!type) return value;
    if (!type.hasStaticShape() || type.getEncoding() || type.getRank()!=(int)axes.size()) return {};
    unsigned key=1;for (auto axis:axes) key=key*4+axis;
    if (auto it=cache.find({value,key});it!=cache.end()) return it->second;
    SmallVector<int64_t> shape(type.getShape());
    for (unsigned i=0;i<axes.size();++i) {
      if (shape[i]==1) continue;
      if (shape[i]!=original[axes[i]]) return {};
      shape[i]=sizes[axes[i]];
    }
    auto target=RankedTensorType::get(shape,type.getElementType());
    auto *op=value.getDefiningOp();if (!op) return {};
    Value result;
    if (auto range=dyn_cast<triton::MakeRangeOp>(op)) {
      int64_t start=range.getStart()+offsets[axes[0]];
      // MakeRange exposes unsigned bounds. A lifted mask can have a negative
      // local origin; keep that displacement in signed arithmetic instead.
      result=affineAxis(b,op->getLoc(),target.getElementType(),shape[0],{start,1});
    } else if (auto c=dyn_cast<arith::ConstantOp>(op)) {
      auto dense=dyn_cast<DenseElementsAttr>(c.getValue());
      if (!dense || !dense.isSplat()) return {};
      result=b.create<arith::ConstantOp>(op->getLoc(),DenseElementsAttr::get(target,dense.getSplatValue<Attribute>()));
    } else {
      SmallVector<int> inputAxes=axes;
      if (auto expand=dyn_cast<triton::ExpandDimsOp>(op)) inputAxes.erase(inputAxes.begin()+expand.getAxis());
      else if (auto trans=dyn_cast<triton::TransOp>(op))
        for (unsigned i=0;i<axes.size();++i) inputAxes[trans.getOrder()[i]]=axes[i];
      else if (!isa<triton::SplatOp,triton::BroadcastOp>(op) && !projectableElementwise(op)) return {};
      IRMapping mapping;
      for (Value operand:op->getOperands()) {
        Value mapped=clone(operand,inputAxes);if (!mapped) return {};
        mapping.map(operand,mapped);
      }
      Operation *copy=b.clone(*op,mapping);copy->getResult(0).setType(target);
      for (auto name:{"tt.divisibility","tt.contiguity","tt.constancy"}) copy->removeAttr(name);
      result=copy->getResult(0);
      if (isa<arith::DivSIOp,arith::RemSIOp>(copy)) {
        auto d=coordinateProof::constant(copy->getOperand(1));
        auto span=coordinateProof::checkedRange(copy->getOperand(0));
        if (d && *d>0 && span && span->first>=0 && span->first / *d==span->second / *d) {
          int64_t q=span->first / *d;
          Value constant=b.create<arith::ConstantOp>(op->getLoc(),DenseElementsAttr::get(target,
            b.getIntegerAttr(type.getElementType(),isa<arith::DivSIOp>(copy)?q:q*(*d))));
          if (isa<arith::DivSIOp>(copy)) result=constant;
          else result=b.create<arith::SubIOp>(op->getLoc(),copy->getOperand(0),constant);
          b.eraseOp(copy);
        }
      } else if (auto cmp=dyn_cast<arith::CmpIOp>(copy)) {
        auto a=coordinateProof::checkedRange(cmp.getLhs());
        auto c=coordinateProof::checkedRange(cmp.getRhs());
        std::optional<bool> truth;
        if (a && c) switch (cmp.getPredicate()) {
          case arith::CmpIPredicate::slt:
            if(a->second<c->first) truth=true;else if(a->first>=c->second) truth=false;break;
          case arith::CmpIPredicate::sle:
            if(a->second<=c->first) truth=true;else if(a->first>c->second) truth=false;break;
          case arith::CmpIPredicate::sgt:
            if(a->first>c->second) truth=true;else if(a->second<=c->first) truth=false;break;
          case arith::CmpIPredicate::sge:
            if(a->first>=c->second) truth=true;else if(a->second<c->first) truth=false;break;
          default:break;
        }
        if (truth) result=b.create<arith::ConstantOp>(op->getLoc(),
            DenseElementsAttr::get(target,b.getBoolAttr(*truth)));
        else {
          auto integer=cast<RankedTensorType>(cmp.getLhs().getType()).getElementType();
          if (integer.isInteger(32) || integer.isInteger(64))
            for (int axis=0;axis<target.getRank();++axis) {
              auto lhs=axisAffine(cmp.getLhs(),axis),rhs=axisAffine(cmp.getRhs(),axis);
              if (!lhs || !rhs) continue;
              Value comparison=compareAxis(b,op->getLoc(),shape[axis],*lhs,*rhs,cmp.getPredicate());
              if (!comparison) {
                Value av=affineAxis(b,op->getLoc(),integer,shape[axis],*lhs);
                Value bv=affineAxis(b,op->getLoc(),integer,shape[axis],*rhs);
                comparison=b.create<arith::CmpIOp>(op->getLoc(),cmp.getPredicate(),av,bv);
              }
              result=broadcastAxis(comparison,axis,shape,b,op->getLoc());break;
            }
        }
        if (result!=copy->getResult(0)) b.eraseOp(copy);
      } else if (auto andOp=dyn_cast<arith::AndIOp>(copy); andOp && target.getElementType().isInteger(1)) {
        auto a=coordinateProof::constant(andOp.getLhs()),c=coordinateProof::constant(andOp.getRhs());
        if ((a && !*a) || (c && !*c)) result=b.create<arith::ConstantOp>(op->getLoc(),DenseElementsAttr::get(target,b.getBoolAttr(false)));
        else if(a) result=andOp.getRhs();else if(c) result=andOp.getLhs();
        if (result!=copy->getResult(0)) b.eraseOp(copy);
      }
    }
    cache[{value,key}]=result;return result;
  }
};

bool retainsTensorPeriod(Value value, unsigned &visits) {
  if (!value || ++visits>512) return true;
  if (!isa<RankedTensorType>(value.getType())) return false;
  auto *op=value.getDefiningOp();if (!op) return false;
  if (isa<arith::DivSIOp,arith::RemSIOp>(op)) return true;
  for (Value operand:op->getOperands()) if (retainsTensorPeriod(operand,visits)) return true;
  return false;
}

// A static rectangular address, used only to prove that splitting a store does
// not impose an order on colliding lanes. No address enumeration is emitted.
struct RectangleAddress {
  Value base;
  int64_t offset=0;
  SmallVector<int64_t> strides;
  explicit RectangleAddress(unsigned rank) : strides(rank,0) {}
};
std::optional<RectangleAddress> rectangleAddress(Value value,
    SmallVector<int> axes, unsigned rank, unsigned depth=0) {
  if (!value || depth>32) return {};
  RectangleAddress result(rank);
  if (auto c=coordinateProof::constant(value)) {result.offset=*c;return result;}
  if (isa<triton::PointerType>(value.getType())) {result.base=value;return result;}
  auto type=dyn_cast<RankedTensorType>(value.getType());
  if (!type || type.getRank()!=(int)axes.size()) return {};
  auto *op=value.getDefiningOp();if (!op) return {};
  if (auto range=dyn_cast<triton::MakeRangeOp>(op)) {
    result.offset=range.getStart();result.strides[axes[0]]=1;return result;
  }
  if (auto expand=dyn_cast<triton::ExpandDimsOp>(op)) {
    axes.erase(axes.begin()+expand.getAxis());
    return rectangleAddress(expand.getSrc(),axes,rank,depth+1);
  }
  if (auto trans=dyn_cast<triton::TransOp>(op)) {
    auto inputAxes=axes;
    for (unsigned i=0;i<axes.size();++i) inputAxes[trans.getOrder()[i]]=axes[i];
    return rectangleAddress(trans.getSrc(),inputAxes,rank,depth+1);
  }
  if (isa<triton::SplatOp,triton::BroadcastOp,arith::ExtSIOp,arith::IndexCastOp>(op)) {
    if (isa<arith::ExtSIOp,arith::IndexCastOp>(op) && !coordinateProof::checkedRange(value)) return {};
    return rectangleAddress(op->getOperand(0),axes,rank,depth+1);
  }
  if (!isa<triton::AddPtrOp,arith::AddIOp,arith::SubIOp,arith::MulIOp>(op)) return {};
  if (!isa<triton::AddPtrOp>(op) && !coordinateProof::checkedRange(value)) return {};
  auto a=rectangleAddress(op->getOperand(0),axes,rank,depth+1);
  auto b=rectangleAddress(op->getOperand(1),axes,rank,depth+1);
  if (!a || !b || (a->base && b->base)) return {};
  int64_t left=1,right=isa<arith::SubIOp>(op)?-1:1;
  if (isa<arith::MulIOp>(op)) {
    if (a->base || b->base) return {};
    auto ac=coordinateProof::constant(op->getOperand(0));
    auto bc=coordinateProof::constant(op->getOperand(1));
    if (!ac && !bc) return {};
    if (ac) {left=0;right=*ac;}
    else {left=*bc;right=0;}
  }
  result.base=a->base?a->base:b->base;
  auto assign=[](int64_t &to,__int128 n) {
    if (n<INT64_MIN || n>INT64_MAX) return false;
    to=(int64_t)n;return true;
  };
  if (!assign(result.offset,(__int128)left*a->offset+(__int128)right*b->offset)) return {};
  for (unsigned i=0;i<rank;++i)
    if (!assign(result.strides[i],(__int128)left*a->strides[i]+(__int128)right*b->strides[i])) return {};
  return result;
}

// Put each static leaf in the same mixed-radix coordinate system. If every
// digit interval stays within its radix, unequal rectangles are disjoint iff
// at least one digit interval is disjoint. This covers wrapped columns while
// preserving arbitrarily many rows, without visiting every lane.
bool disjointStoreRectangles(ArrayRef<RectangleAddress> addresses,
                             ArrayRef<SmallVector<int64_t>> shapes) {
  if (addresses.empty()) return false;
  auto &first=addresses.front();unsigned rank=first.strides.size();
  SmallVector<unsigned> order;
  for (unsigned axis=0;axis<rank;++axis) {
    if (first.strides[axis]<=0) {
      for (auto &shape:shapes) if (shape[axis]>1) return false;
      continue;
    }
    order.push_back(axis);
  }
  llvm::sort(order,[&](unsigned a,unsigned b){return first.strides[a]<first.strides[b];});
  for (unsigned i=1;i<order.size();++i)
    if (first.strides[order[i]]%first.strides[order[i-1]] ||
        first.strides[order[i]]==first.strides[order[i-1]]) return false;
  using Interval=std::pair<int64_t,int64_t>;
  SmallVector<SmallVector<Interval>> regions;
  for (auto [leaf,a]:llvm::enumerate(addresses)) {
    if (!a.base || a.base!=first.base || a.offset<0 || a.strides!=first.strides) return false;
    SmallVector<Interval> region;
    if (order.empty()) region.push_back({a.offset,a.offset});
    else {
      int64_t unit=first.strides[order[0]];
      if (a.offset%unit!=first.offset%unit) return false;
      for (unsigned i=0;i<order.size();++i) {
        auto axis=order[i];int64_t start=a.offset/a.strides[axis];
        int64_t radix=i+1<order.size()?a.strides[order[i+1]]/a.strides[axis]:INT64_MAX;
        if (i+1<order.size()) start%=radix;
        __int128 end=(__int128)start+shapes[leaf][axis]-1;
        if (end>=radix) return false;
        region.push_back({start,(int64_t)end});
      }
    }
    for (auto &prior:regions) {
      bool disjoint=false;
      for (unsigned i=0;i<region.size();++i)
        disjoint |= region[i].second<prior[i].first || prior[i].second<region[i].first;
      if (!disjoint) return false;
    }
    regions.push_back(region);
  }
  return true;
}

Value materializeRectangleAddress(const RectangleAddress &address,
    ArrayRef<int64_t> shape, PatternRewriter &b, Location loc) {
  Value base=address.base;
  if (address.offset) {
    Value offset=b.create<arith::ConstantOp>(loc,b.getI64IntegerAttr(address.offset));
    base=b.create<triton::AddPtrOp>(loc,base.getType(),base,offset);
  }
  Value pointer=base;
  SmallVector<int64_t> partial(shape.size(),1);
  for (unsigned axis=0;axis<shape.size();++axis) {
    if (!address.strides[axis] || shape[axis]==1) continue;
    partial[axis]=shape[axis];
    auto ptrType=RankedTensorType::get(partial,base.getType());
    if (isa<triton::PointerType>(pointer.getType()))
      pointer=b.create<triton::SplatOp>(loc,ptrType,pointer);
    else if (pointer.getType()!=ptrType)
      pointer=b.create<triton::BroadcastOp>(loc,ptrType,pointer);
    Value coordinate=affineAxis(b,loc,b.getI64Type(),shape[axis],{0,address.strides[axis]});
    coordinate=broadcastAxis(coordinate,axis,partial,b,loc);
    pointer=b.create<triton::AddPtrOp>(loc,pointer.getType(),pointer,coordinate);
  }
  auto full=RankedTensorType::get(shape,base.getType());
  if (isa<triton::PointerType>(pointer.getType())) pointer=b.create<triton::SplatOp>(loc,full,pointer);
  else if (pointer.getType()!=full) pointer=b.create<triton::BroadcastOp>(loc,full,pointer);
  return pointer;
}

// Narrow only a completely proven fallback integer expression. This does not
// change address widths, and an unbounded or wrapping intermediate keeps its
// original type. In particular, do not let avoidable i64 lane arithmetic impose
// a scalar-padded layout on an otherwise vectorizable memory transfer.
Value narrowFallbackInteger(Value value, PatternRewriter &b,
                           llvm::DenseMap<Value,Value> &cache) {
  auto type=dyn_cast<RankedTensorType>(value.getType());
  if (!type) return {};
  if (type.getElementType().isInteger(32)) return value;
  if (!type.getElementType().isInteger(64)) return {};
  if (auto found=cache.find(value);found!=cache.end()) return found->second;
  auto range=coordinateProof::checkedRange(value);
  if (!range || range->first<INT32_MIN || range->second>INT32_MAX) return {};
  auto *op=value.getDefiningOp();if (!op) return {};
  auto target=RankedTensorType::get(type.getShape(),b.getI32Type());
  Value result;
  if (auto ext=dyn_cast<arith::ExtSIOp>(op)) {
    result=narrowFallbackInteger(ext.getIn(),b,cache);
  } else if (auto n=coordinateProof::constant(value)) {
    result=b.create<arith::ConstantOp>(op->getLoc(),
        DenseElementsAttr::get(target,b.getI32IntegerAttr(*n)));
  } else if (isa<arith::AddIOp,arith::SubIOp,arith::MulIOp,
                 triton::BroadcastOp,triton::ExpandDimsOp,triton::TransOp>(op)) {
    IRMapping mapping;
    for (Value operand:op->getOperands()) {
      Value mapped=narrowFallbackInteger(operand,b,cache);
      if (!mapped) return {};
      mapping.map(operand,mapped);
    }
    Operation *copy=b.clone(*op,mapping);copy->getResult(0).setType(target);
    for (auto name:{"tt.divisibility","tt.contiguity","tt.constancy"}) copy->removeAttr(name);
    result=copy->getResult(0);
  }
  if (result) cache[value]=result;
  return result;
}
Value normalizeLaneFallback(Value value, PatternRewriter &b,
                            llvm::DenseMap<Value,Value> &cache,
                            llvm::DenseMap<Value,Value> &integerCache) {
  if (auto found=cache.find(value);found!=cache.end()) return found->second;
  auto *op=value.getDefiningOp();if (!op) return value;
  Value result=value;
  if (auto cast=dyn_cast<arith::SIToFPOp>(op)) {
    Value input=narrowFallbackInteger(cast.getIn(),b,integerCache);
    if (input && input!=cast.getIn())
      result=b.create<arith::SIToFPOp>(op->getLoc(),value.getType(),input);
  } else if (isa<arith::AddFOp,arith::SubFOp,arith::MulFOp,
                 arith::ExtFOp,arith::TruncFOp>(op)) {
    IRMapping mapping;bool changed=false;
    for (Value operand:op->getOperands()) {
      Value mapped=normalizeLaneFallback(operand,b,cache,integerCache);
      changed|=mapped!=operand;mapping.map(operand,mapped);
    }
    if (changed) result=b.clone(*op,mapping)->getResult(0);
  }
  cache[value]=result;return result;
}

using MaskInterval = std::pair<int64_t,int64_t>;
// Recover only conjunctions of static, axis-local interval predicates. This
// describes validity, not memory addresses: the real load mask is unchanged.
// Retaining the axis map through transpose/broadcast is essential when two
// original axes happen to have the same extent.
bool maskBox(Value value, SmallVector<int> axes,
             SmallVectorImpl<MaskInterval> &bounds, unsigned depth=0) {
  if (!value || depth>32) return false;
  if (auto truth=coordinateProof::constant(value)) {
    if (!*truth) bounds.front()={0,0};
    return true;
  }
  auto *op=value.getDefiningOp();
  if (auto andOp=dyn_cast_or_null<arith::AndIOp>(op))
    return maskBox(andOp.getLhs(),axes,bounds,depth+1) &&
           maskBox(andOp.getRhs(),axes,bounds,depth+1);
  if (auto expand=dyn_cast_or_null<triton::ExpandDimsOp>(op)) {
    axes.erase(axes.begin()+expand.getAxis());
    return maskBox(expand.getSrc(),axes,bounds,depth+1);
  }
  if (auto broadcast=dyn_cast_or_null<triton::BroadcastOp>(op))
    return maskBox(broadcast.getSrc(),axes,bounds,depth+1);
  if (auto trans=dyn_cast_or_null<triton::TransOp>(op)) {
    auto input=axes;
    for (unsigned i=0;i<axes.size();++i) input[trans.getOrder()[i]]=axes[i];
    return maskBox(trans.getSrc(),input,bounds,depth+1);
  }
  auto cmp=dyn_cast_or_null<arith::CmpIOp>(op);
  auto type=dyn_cast<RankedTensorType>(value.getType());
  if (!cmp || !type || type.getRank()!=(int)axes.size()) return false;
  for (unsigned axis=0;axis<axes.size();++axis) {
    auto a=axisAffine(cmp.getLhs(),axis),c=axisAffine(cmp.getRhs(),axis);
    if (!a || !c) continue;
    auto test=[&](int64_t lane)->std::optional<bool> {
      __int128 lhs=(__int128)a->start+(__int128)a->step*lane;
      __int128 rhs=(__int128)c->start+(__int128)c->step*lane;
      switch(cmp.getPredicate()) {
      case arith::CmpIPredicate::slt:return lhs<rhs;
      case arith::CmpIPredicate::sle:return lhs<=rhs;
      case arith::CmpIPredicate::sgt:return lhs>rhs;
      case arith::CmpIPredicate::sge:return lhs>=rhs;
      default:return {};
      }
    };
    int64_t length=type.getDimSize(axis);
    if (length<=0) return false;
    auto first=test(0),last=test(length-1);
    if (!first || !last) return false;
    if (*first==*last) {
      if (!*first) bounds.front()={0,0};
      return true;
    }
    // A signed affine comparison is monotone over the proven local interval.
    int64_t lo=1,hi=length-1;
    while (lo<hi) {
      int64_t mid=lo+(hi-lo)/2;
      if (*test(mid)==*first) lo=mid+1;else hi=mid;
    }
    auto &bound=bounds[axes[axis]];
    if (*first) bound.second=std::min(bound.second,lo);
    else bound.first=std::max(bound.first,lo);
    return true;
  }
  return false;
}

// A single cut axis often repeats the same row predicate in every piece.
// Union its column intervals in one dimension, then broadcast the common
// predicates once. Do not materialize a whole-tile boolean union per piece.
Value factorPartitionMask(ArrayRef<SmallVector<MaskInterval>> boxes,
                          unsigned cutAxis, ArrayRef<int64_t> shape,
                          PatternRewriter &b, Location loc) {
  SmallVector<SmallVector<MaskInterval>> active;
  for (auto &box:boxes) {
    if (llvm::any_of(box,[](auto range){return range.first>=range.second;})) continue;
    if (!active.empty())
      for (unsigned axis=0;axis<shape.size();++axis)
        if (axis!=cutAxis && box[axis]!=active.front()[axis]) return {};
    active.push_back(box);
  }
  auto fullType=RankedTensorType::get(shape,b.getI1Type());
  if (active.empty()) return b.create<arith::ConstantOp>(loc,
      DenseElementsAttr::get(fullType,b.getBoolAttr(false)));
  SmallVector<MaskInterval> intervals;
  for (auto &box:active) intervals.push_back(box[cutAxis]);
  llvm::sort(intervals);
  SmallVector<MaskInterval> merged;
  for (auto interval:intervals) {
    if (!merged.empty() && interval.first<=merged.back().second)
      merged.back().second=std::max(merged.back().second,interval.second);
    else merged.push_back(interval);
  }
  auto intervalMask=[&](unsigned axis,MaskInterval interval)->Value {
    Value result=compareAxis(b,loc,shape[axis],{0,1},{interval.second,0},arith::CmpIPredicate::slt);
    if (interval.first) {
      Value lower=compareAxis(b,loc,shape[axis],{0,1},{interval.first,0},arith::CmpIPredicate::sge);
      result=b.create<arith::AndIOp>(loc,result,lower);
    }
    return result;
  };
  Value axisMask;
  for (auto interval:merged) {
    Value piece=intervalMask(cutAxis,interval);
    axisMask=axisMask?b.create<arith::OrIOp>(loc,axisMask,piece):piece;
  }
  Value result=broadcastAxis(axisMask,cutAxis,shape,b,loc);
  for (unsigned axis=0;axis<shape.size();++axis) {
    if (axis==cutAxis || active.front()[axis]==MaskInterval{0,shape[axis]}) continue;
    Value common=broadcastAxis(intervalMask(axis,active.front()[axis]),axis,shape,b,loc);
    result=b.create<arith::AndIOp>(loc,result,common);
  }
  return result;
}

template<typename Op>
LogicalResult splitRectangle(Op op, PatternRewriter &rewriter) {
  constexpr bool isLoad=std::is_same_v<Op,triton::LoadOp>;
  auto ptrType=dyn_cast<RankedTensorType>(op.getPtr().getType());
  if (!ptrType) return failure();
  auto type=RankedTensorType::get(ptrType.getShape(),
      cast<triton::PointerType>(ptrType.getElementType()).getPointeeType(),ptrType.getEncoding());
  if (!type || !type.hasStaticShape() || type.getEncoding() || type.getRank()<2 || type.getRank()>3 ||
      op->hasAttr("tts.segmented")) return failure();
  if constexpr(isLoad) {if (op.getIsVolatile()) return failure();}
  SmallVector<int> axes;for (int i=0;i<type.getRank();++i) axes.push_back(i);
  RectangleCuts plan(type.getShape());
  if (!plan.collect(op.getPtr(),axes) || (op.getMask() && !plan.collect(op.getMask(),axes))) return failure();
  unsigned leaves=1;for (auto &cuts:plan.cuts) leaves*=cuts.size()-1;
  if (!plan.hasPartialPeriod || leaves<=1 || leaves>8) return failure();
  unsigned splitAxes=0;for (auto &cuts:plan.cuts) splitAxes+=cuts.size()>2;
  // A single cut axis is an interval partition. For a Cartesian product of
  // cuts, preserve the rectangular insert representation: nested concats
  // introduce multiple transpose chains and inflate packed-mask storage.
  bool concatAssembly=type.getRank()==2 && splitAxes==1;
  Block scratch;PatternRewriter b(rewriter.getContext());b.setInsertionPointToEnd(&scratch);
  Value result,assembledMask;
  SmallVector<Value> loadedPieces;
  SmallVector<SmallVector<MaskInterval>> maskBoxes;
  bool factorMask=concatAssembly;
  bool fullOther=false,requiresDenseSegmentLayout=false;
  if constexpr(isLoad) {
    if (!concatAssembly)
      result=b.create<tensor::EmptyOp>(op.getLoc(),type.getShape(),type.getElementType());
    // Restore every observable fallback after joining the disjoint pieces.
    // Filling individual carriers couples the masked transfer layout to
    // subsequent slice assembly and initializes invisible padding repeatedly.
    fullOther=bool(op.getMask()) && bool(op.getOther());
  }
  SmallVector<RectangleAddress> addresses;
  SmallVector<SmallVector<int64_t>> leafShapes;
  SmallVector<SmallVector<int64_t>> cuts;
  for (auto &axis:plan.cuts) cuts.emplace_back(axis.begin(),axis.end());
  for (unsigned leaf=0;leaf<leaves;++leaf) {
    SmallVector<int64_t> starts,sizes;unsigned cursor=leaf;
    for (auto &axis:cuts) {
      unsigned i=cursor%(axis.size()-1);cursor/=axis.size()-1;
      starts.push_back(axis[i]);sizes.push_back(axis[i+1]-axis[i]);
    }
    RectangleClone clone{type.getShape(),starts,sizes,b};
    Value ptr=clone.clone(op.getPtr(),axes), mask;
    if (!ptr) return failure();
    if (op.getMask()) {mask=clone.clone(op.getMask(),axes);if (!mask) return failure();}
    auto address=rectangleAddress(ptr,axes,type.getRank());
    if (address && address->base)
      ptr=materializeRectangleAddress(*address,sizes,b,op.getLoc());
    unsigned visits=0;
    if (retainsTensorPeriod(ptr,visits)) return failure();
    visits=0;if (mask && retainsTensorPeriod(mask,visits)) return failure();
    SmallVector<OpFoldResult> offsetsOFR,sizesOFR,stridesOFR;
    for (int i=0;i<type.getRank();++i) {
      offsetsOFR.push_back(b.getIndexAttr(starts[i]));sizesOFR.push_back(b.getIndexAttr(sizes[i]));
      stridesOFR.push_back(b.getIndexAttr(1));
    }
    if constexpr(isLoad) {
      Value other;
      if (op.getOther() && !fullOther) other=b.create<tensor::ExtractSliceOp>(op.getLoc(),
        RankedTensorType::get(sizes,type.getElementType()),op.getOther(),offsetsOFR,sizesOFR,stridesOFR);
      Value loaded;
      auto valid=mask?coordinateProof::constant(mask):std::optional<int64_t>();
      if (valid && !*valid) {
        // No memory operation is emitted for a wholly inactive piece. Use its
        // observable fallback directly: an empty carrier would otherwise be
        // read by concat before any write, even when the final select masks it.
        if (!other && op.getOther())
          other=b.create<tensor::ExtractSliceOp>(op.getLoc(),
              RankedTensorType::get(sizes,type.getElementType()),op.getOther(),
              offsetsOFR,sizesOFR,stridesOFR);
        loaded=other?other:b.create<tensor::EmptyOp>(op.getLoc(),sizes,type.getElementType());
      }
      else {
        // Keep the real memory mask; restore fallback values after joining.
        // Invalid carrier lanes are not observable and need no initialization.
        // A strided transfer may use one 32-byte DMA channel per element.
        // Keep the dense destination row and the channel row proportional:
        // rounding only one of them makes downstream deinterleave invalid.
        // Capacity is extended by at most one required row block, and the
        // original logical extent remains part of the real memory mask.
        SmallVector<int64_t> capacity(sizes),zero(sizes.size(),0);
        Value loadPtr=ptr,loadMask=mask,loadOther=other;
        unsigned bits=type.getElementType().getIntOrFloatBitWidth();
        // A singleton axis has no physical stride to recover. Padding it
        // would turn a row-strided vector into an artificial rank-two load;
        // that layout can then spread through concat into adjacent pieces.
        bool strided=address && address->base && sizes.size()==2 &&
            sizes.back()>1 && address->strides.back()>1;
        if (strided && (bits==16 || bits==32)) {
          requiresDenseSegmentLayout=true;
          int64_t block=256/bits;
          // A 32-bit transpose needs one of its two dimensions to be
          // double-block aligned. If the row count is not, the backend pads
          // the column stride to 64 bytes. Reserve that same stride before
          // planning deinterleave, avoiding a separate full-carrier copy.
          if (bits==32 && ((sizes.front()/block+(sizes.front()%block!=0))%2))
            block*=2;
          capacity.back()=((sizes.back()+block-1)/block)*block;
        }
        if (capacity!=sizes) {
          loadPtr=materializeRectangleAddress(*address,capacity,b,op.getLoc());
          RectangleClone extend{sizes,zero,capacity,b};
          if (mask) {
            loadMask=extend.clone(mask,axes);if (!loadMask) return failure();
            // An origin axis of length one remains a broadcast axis during
            // cloning. Materialize that broadcast before intersecting it with
            // the larger carrier's logical extent mask.
            auto maskType=RankedTensorType::get(capacity,b.getI1Type());
            if (loadMask.getType()!=maskType)
              loadMask=b.create<triton::BroadcastOp>(op.getLoc(),maskType,loadMask);
          }
          Value bound=compareAxis(b,op.getLoc(),capacity.back(),{0,1},
              {sizes.back(),0},arith::CmpIPredicate::slt);
          bound=broadcastAxis(bound,capacity.size()-1,capacity,b,op.getLoc());
          loadMask=loadMask?b.create<arith::AndIOp>(op.getLoc(),loadMask,bound):bound;
          if (other) {
            // Clone the original fallback, not an extracted logical slice.
            RectangleClone fallback{type.getShape(),starts,capacity,b};
            loadOther=fallback.clone(op.getOther(),axes);
            if (!loadOther) return failure();
          }
        }
        auto load=b.create<triton::LoadOp>(op.getLoc(),loadPtr,loadMask,loadOther,
            op.getCache(),op.getEvict(),op.getIsVolatile());
        load->setAttr("tts.segmented",b.getUnitAttr());loaded=load.getResult();
        if (capacity!=sizes) {
          SmallVector<OpFoldResult> zeros(sizes.size(),b.getIndexAttr(0));
          loaded=b.create<tensor::ExtractSliceOp>(op.getLoc(),
              RankedTensorType::get(sizes,type.getElementType()),loaded,
              zeros,sizesOFR,stridesOFR);
        }

      }
      if (concatAssembly) loadedPieces.push_back(loaded);
      else result=b.create<tensor::InsertSliceOp>(op.getLoc(),loaded,result,offsetsOFR,sizesOFR,stridesOFR);
      if (fullOther) {
        if (factorMask) {
          SmallVector<MaskInterval> box;
          for (int64_t size:sizes) box.push_back({0,size});
          if (!maskBox(mask,axes,box)) factorMask=false;
          else {
            for (unsigned axis=0;axis<box.size();++axis) {
              box[axis].first+=starts[axis];box[axis].second+=starts[axis];
            }
            maskBoxes.push_back(std::move(box));
          }
        }
        // Recreate validity in original lane coordinates. Avoid inserting
        // non-byte-aligned i1 slices: downstream mask packing is not ordinary
        // element-sized slice copying. Memory itself still uses the local mask.
        SmallVector<int64_t> origin;for (int64_t start:starts) origin.push_back(-start);
        RectangleClone lift{sizes,origin,type.getShape(),b};
        Value piece=lift.clone(mask,axes);if (!piece) return failure();
        auto fullMaskType=RankedTensorType::get(type.getShape(),b.getI1Type());
        if (piece.getType()!=fullMaskType)
          piece=b.create<triton::BroadcastOp>(op.getLoc(),fullMaskType,piece);
        for (unsigned axis=0;axis<starts.size();++axis) {
          if (!starts[axis] && sizes[axis]==type.getDimSize(axis)) continue;
          auto constrain=[&](int64_t bound,arith::CmpIPredicate predicate) {
            Value limit=compareAxis(b,op.getLoc(),type.getDimSize(axis),{0,1},{bound,0},predicate);
            limit=broadcastAxis(limit,axis,type.getShape(),b,op.getLoc());
            piece=b.create<arith::AndIOp>(op.getLoc(),piece,limit);
          };
          if (starts[axis]) constrain(starts[axis],arith::CmpIPredicate::sge);
          if (starts[axis]+sizes[axis]<type.getDimSize(axis))
            constrain(starts[axis]+sizes[axis],arith::CmpIPredicate::slt);
        }
        assembledMask=assembledMask?b.create<arith::OrIOp>(op.getLoc(),assembledMask,piece):piece;
      }
    } else {
      auto valid=mask?coordinateProof::constant(mask):std::optional<int64_t>();
      if (valid && !*valid) continue;
      if (!address) return failure();
      addresses.push_back(*address);leafShapes.push_back(sizes);
      Value value=b.create<tensor::ExtractSliceOp>(op.getLoc(),
        RankedTensorType::get(sizes,type.getElementType()),op.getValue(),offsetsOFR,sizesOFR,stridesOFR);
      auto store=b.create<triton::StoreOp>(op.getLoc(),ptr,value,mask,op.getBoundaryCheck(),op.getCache(),op.getEvict());
      store->setAttr("tts.segmented",b.getUnitAttr());
    }
  }
  if constexpr(isLoad) if (concatAssembly) {
    // The cut product covers the original tensor exactly. Join complete
    // partitions once per axis instead of overwriting an empty full tile:
    // that overwrite chain can make downstream concat recovery read portions
    // of an intermediate tensor which have not yet been populated.
    // Leaves are enumerated with axis zero varying fastest.
    for (unsigned axis=0;axis<cuts.size();++axis) {
      unsigned count=cuts[axis].size()-1;
      if (count==1) continue;
      SmallVector<Value> joined;
      for (unsigned start=0;start<loadedPieces.size();start+=count) {
        auto inputs=ArrayRef<Value>(loadedPieces).slice(start,count);
        auto partType=cast<RankedTensorType>(inputs.front().getType());
        SmallVector<int64_t> shape(partType.getShape());
        shape[axis]=type.getDimSize(axis);
        joined.push_back(b.create<tensor::ConcatOp>(op.getLoc(),
            RankedTensorType::get(shape,type.getElementType()),axis,inputs));
      }
      loadedPieces=std::move(joined);
    }
    if (loadedPieces.size()!=1 || loadedPieces.front().getType()!=type)
      return failure();
    result=loadedPieces.front();
  }
  if constexpr(isLoad) if (fullOther) {
    if (factorMask) {
      unsigned cutAxis=0;while(cuts[cutAxis].size()==2) ++cutAxis;
      if (Value factored=factorPartitionMask(maskBoxes,cutAxis,type.getShape(),b,op.getLoc()))
        assembledMask=factored;
    }
    // Preserve the original fallback computation and select once after lane
    // order recovery. Slicing other first can spread i64 scalar layouts into
    // each transfer's buffer, and duplicates fallback computation per piece.
    llvm::DenseMap<Value,Value> fallbackCache,integerCache;
    Value other=normalizeLaneFallback(op.getOther(),b,fallbackCache,integerCache);
    auto select=b.create<arith::SelectOp>(op.getLoc(),assembledMask,result,other);
    select->setAttr("tts.preserve_lane_fallback",b.getUnitAttr());
    result=select;
  }
  if constexpr(!isLoad) if (!addresses.empty() && !disjointStoreRectangles(addresses,leafShapes)) return failure();
  // Publish the layout requirement only after every leaf has been validated.
  // A2/A3 deinterleave requires a dense consumer and proportional row strides;
  // automatic storage alignment can otherwise repad that consumer after the
  // transfer has already been planned. Unsegmented/aligned kernels are unmarked.
  if (requiresDenseSegmentLayout)
    op->template getParentOfType<ModuleOp>()->setAttr(
        "tts.require_dense_segment_layout",rewriter.getUnitAttr());
  while (!scratch.empty()) rewriter.moveOpBefore(&scratch.front(),op);
  if constexpr(isLoad) rewriter.replaceOp(op,result);
  else rewriter.eraseOp(op);
  return success();
}

// -1 denotes a value constant along every axis. Other values denote the sole
// varying axis in that value's own shape. Absence means nonprojectable.
struct Projection {
  int64_t extent;
  int64_t pinnedExtent = 0, pinnedIndex = 0;
  explicit Projection(int64_t extent, int64_t pinnedExtent = 0,
                      int64_t pinnedIndex = 0)
      : extent(extent), pinnedExtent(pinnedExtent), pinnedIndex(pinnedIndex) {}
  llvm::DenseMap<Value, std::optional<int64_t>> axes;
  llvm::DenseMap<Value, Value> projected;

  std::optional<int64_t> axis(Value value) {
    if (!value)
      return std::nullopt;
    if (auto it = axes.find(value); it != axes.end())
      return it->second;
    auto result = analyze(value);
    axes[value] = result;
    return result;
  }

  std::optional<int64_t> analyze(Value value) {
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type)
      return -1;
    if (!type.hasStaticShape() || type.getEncoding())
      return std::nullopt;
    if (auto constant = value.getDefiningOp<arith::ConstantOp>()) {
      auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
      if (dense && dense.isSplat())
        return -1;
      if (type.getRank() == 1 && type.getDimSize(0) == extent)
        return 0;
      return std::nullopt;
    }
    if (value.getDefiningOp<triton::SplatOp>())
      return -1;
    // A pre-existing vector is an atomic projection leaf regardless of how it
    // was computed. Pure expand/broadcast paths prove equality on removed axes.
    if (type.getRank() == 1 && type.getDimSize(0) == extent)
      return 0;
    if (auto range = value.getDefiningOp<triton::MakeRangeOp>()) {
      if (type.getRank() != 1)
        return std::nullopt;
      if (type.getDimSize(0) == extent)
        return 0;
      if (pinnedExtent && type.getDimSize(0) == pinnedExtent)
        return -1;
      return std::nullopt;
    }
    if (auto expand = value.getDefiningOp<triton::ExpandDimsOp>()) {
      auto a = axis(expand.getSrc());
      if (!a || *a < 0)
        return a;
      return *a >= expand.getAxis() ? *a + 1 : *a;
    }
    if (auto broadcast = value.getDefiningOp<triton::BroadcastOp>()) {
      auto a = axis(broadcast.getSrc());
      if (!a || *a < 0)
        return a;
      if (type.getDimSize(*a) != extent)
        return std::nullopt;
      return a;
    }
    if (auto trans = value.getDefiningOp<triton::TransOp>()) {
      auto a = axis(trans.getSrc());
      if (!a || *a < 0)
        return a;
      for (auto [i, inputAxis] : llvm::enumerate(trans.getOrder()))
        if (inputAxis == *a)
          return i;
      return std::nullopt;
    }
    auto *op = value.getDefiningOp();
    if (!op) {
      if (type.getRank() == 1 && type.getDimSize(0) == extent)
        return 0;
      return std::nullopt;
    }
    if (!projectableElementwise(op) || op->getNumResults() != 1)
      return std::nullopt;
    int64_t active = -1;
    for (Value operand : op->getOperands()) {
      auto a = axis(operand);
      if (!a || (*a >= 0 && active >= 0 && *a != active))
        return std::nullopt;
      if (*a >= 0)
        active = *a;
    }
    if (active >= 0 && type.getDimSize(active) != extent)
      return std::nullopt;
    return active;
  }

  Value project(Value value, PatternRewriter &rewriter) {
    if (!value)
      return {};
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type)
      return value;
    if (auto it = projected.find(value); it != projected.end())
      return it->second;
    if (!axis(value))
      return {};
    if (type.getRank() == 1 && type.getDimSize(0) == extent)
      return value;
    auto target = RankedTensorType::get({extent}, type.getElementType());
    auto *op = value.getDefiningOp();
    Value result;
    if (auto expand = dyn_cast_or_null<triton::ExpandDimsOp>(op))
      result = project(expand.getSrc(), rewriter);
    else if (auto broadcast = dyn_cast_or_null<triton::BroadcastOp>(op))
      result = project(broadcast.getSrc(), rewriter);
    else if (auto trans = dyn_cast_or_null<triton::TransOp>(op))
      result = project(trans.getSrc(), rewriter);
    else if (auto splat = dyn_cast_or_null<triton::SplatOp>(op))
      result = rewriter.create<triton::SplatOp>(op->getLoc(), target,
                                                splat.getSrc());
    else if (auto range = dyn_cast_or_null<triton::MakeRangeOp>(op)) {
      auto attr = DenseElementsAttr::get(target,
          rewriter.getI32IntegerAttr(range.getStart() + pinnedIndex));
      result = rewriter.create<arith::ConstantOp>(op->getLoc(), attr);
    } else if (auto constant = dyn_cast_or_null<arith::ConstantOp>(op)) {
      auto dense = cast<DenseElementsAttr>(constant.getValue());
      auto attr = DenseElementsAttr::get(target, dense.getSplatValue<Attribute>());
      result = rewriter.create<arith::ConstantOp>(op->getLoc(), attr);
    } else {
      IRMapping mapping;
      for (Value operand : op->getOperands()) {
        Value mapped = project(operand, rewriter);
        if (!mapped)
          return {};
        mapping.map(operand, mapped);
      }
      Operation *clone = rewriter.clone(*op, mapping);
      clone->getResult(0).setType(target);
      // Per-axis frontend hints belong to the old rank; do not misapply them
      // to the projected vector.
      clone->removeAttr("tt.divisibility");
      clone->removeAttr("tt.contiguity");
      clone->removeAttr("tt.constancy");
      SmallVector<Value> folded;
      if (succeeded(rewriter.tryFold(clone, folded)) && folded.size() == 1) {
        result = folded.front();
        rewriter.eraseOp(clone);
      } else {
        result = clone->getResult(0);
      }
    }
    projected[value] = result;
    return result;
  }
};

Value restore(Value vector, RankedTensorType type, int64_t active,
              PatternRewriter &rewriter, Location loc) {
  Value expanded = vector;
  for (int64_t i = 0; i < type.getRank(); ++i)
    if (i != active)
      expanded = rewriter.create<triton::ExpandDimsOp>(loc, expanded, i);
  auto output = RankedTensorType::get(type.getShape(),
      cast<RankedTensorType>(vector.getType()).getElementType());
  if (expanded.getType() == output)
    return expanded;
  return rewriter.create<triton::BroadcastOp>(loc, output, expanded);
}

template <typename Op>
LogicalResult lift(Op op, PatternRewriter &rewriter, bool optimize) {
  constexpr bool isLoad = std::is_same_v<Op, triton::LoadOp>;
  auto ptrType = dyn_cast<RankedTensorType>(op.getPtr().getType());
  if (!ptrType || !ptrType.hasStaticShape() || ptrType.getEncoding() ||
      ptrType.getRank() < 2 || ptrType.getRank() > 3)
    return failure();
  if constexpr (isLoad)
    if (op.getIsVolatile())
      return failure();

  // Determine the active axis without constructing any operations. Try each
  // final axis as the one-dimensional extent; the dependency analysis rejects
  // genuinely independent varying axes even when their extents are equal.
  for (int64_t active = 0; active < ptrType.getRank(); ++active) {
    int64_t extent = ptrType.getDimSize(active);
    if (extent <= 0)
      continue;
    Projection projection(extent);
    auto ptrAxis = projection.axis(op.getPtr());
    if (!ptrAxis || (*ptrAxis >= 0 && *ptrAxis != active))
      continue;
    auto maskAxis = op.getMask() ? projection.axis(op.getMask())
                                 : std::optional<int64_t>(-1);
    if (!maskAxis || (*maskAxis >= 0 && *maskAxis != active))
      continue;
    if (*ptrAxis < 0 && *maskAxis < 0)
      continue;

    bool fullOther = false;
    if constexpr (isLoad) {
      if (op.getOther()) {
        auto otherAxis = projection.axis(op.getOther());
        fullOther = !otherAxis || (*otherAxis >= 0 && *otherAxis != active);
      }
    } else {
      auto valueAxis = projection.axis(op.getValue());
      // Removing repeated stores is valid only when both their values and
      // predicates are identical along every axis being removed.
      if (!valueAxis || (*valueAxis >= 0 && *valueAxis != active))
        continue;
    }

    Block scratch;
    PatternRewriter local(rewriter.getContext());
    local.setInsertionPointToEnd(&scratch);
    Value ptr = projection.project(op.getPtr(), local);
    Value mask = op.getMask() ? projection.project(op.getMask(), local) : Value();
    if (!ptr || (op.getMask() && !mask))
      continue;
    if constexpr (isLoad) {
      Value other = op.getOther() && !fullOther
                        ? projection.project(op.getOther(), local) : Value();
      if (op.getOther() && !fullOther && !other)
        continue;
      auto projected = local.create<triton::LoadOp>(
          op.getLoc(), ptr, mask, other, op.getCache(), op.getEvict(),
          op.getIsVolatile());
      auto sink = local.create<UnrealizedConversionCastOp>(
          op.getLoc(), TypeRange{projected.getType()},
          ValueRange{projected.getResult()});
      local.setInsertionPoint(projected);
      Value rewrittenMask;
      if (failed(tryRewriteSegmentedLoad(projected, local, optimize,
                                         fullOther ? &rewrittenMask : nullptr)))
        continue;
      Value result = sink.getInputs().front();
      local.eraseOp(sink);
      local.setInsertionPointToEnd(&scratch);
      result = restore(result, ptrType, active, local, op.getLoc());
      if (fullOther) {
        Value fullMask = restore(rewrittenMask, ptrType, active, local, op.getLoc());
        result = local.create<arith::SelectOp>(op.getLoc(), fullMask, result,
                                               op.getOther());
      }
      while (!scratch.empty())
        rewriter.moveOpBefore(&scratch.front(), op);
      rewriter.replaceOp(op, result);
    } else {
      Value value = projection.project(op.getValue(), local);
      if (!value)
        continue;
      auto projected = local.create<triton::StoreOp>(
          op.getLoc(), ptr, value, mask, op.getBoundaryCheck(),
          op.getCache(), op.getEvict());
      local.setInsertionPoint(projected);
      if (failed(tryRewriteSegmentedStore(projected, local, optimize)))
        continue;
      while (!scratch.empty())
        rewriter.moveOpBefore(&scratch.front(), op);
      rewriter.eraseOp(op);
    }
    return success();
  }
  return failure();
}

// Enumerate at most two independent outer lanes at compile time. Every large
// axis still lowers as rectangles. Count actual emitted loads against a hard
// eight-leaf budget before committing the transaction.
LogicalResult liftSmallOuterLoad(triton::LoadOp op, PatternRewriter &rewriter,
                                bool optimize) {
  auto type = dyn_cast<RankedTensorType>(op.getPtr().getType());
  if (!type || type.getRank() != 2 || !type.hasStaticShape() ||
      type.getEncoding() || op.getIsVolatile())
    return failure();
  for (int64_t active = 0; active < 2; ++active) {
    int64_t outer = 1 - active;
    int64_t rows = type.getDimSize(outer), width = type.getDimSize(active);
    if (rows <= 1 || rows > 2 || width <= rows)
      continue;
    Block scratch;
    PatternRewriter local(rewriter.getContext());
    local.setInsertionPointToEnd(&scratch);
    auto outputType = cast<RankedTensorType>(op.getType());
    Value result = local.create<tensor::EmptyOp>(
        op.getLoc(), outputType.getShape(), outputType.getElementType());
    bool supported = true;
    for (int64_t row = 0; row < rows; ++row) {
      Projection projection(width, rows, row);
      auto ptrAxis = projection.axis(op.getPtr());
      auto maskAxis = op.getMask() ? projection.axis(op.getMask())
                                   : std::optional<int64_t>(-1);
      if (!ptrAxis || (*ptrAxis >= 0 && *ptrAxis != active) ||
          !maskAxis || (*maskAxis >= 0 && *maskAxis != active)) {
        supported = false;
        break;
      }
      Value ptr = projection.project(op.getPtr(), local);
      Value mask = op.getMask() ? projection.project(op.getMask(), local) : Value();
      if (!ptr || (op.getMask() && !mask)) {
        supported = false;
        break;
      }
      SmallVector<OpFoldResult> offsets{local.getIndexAttr(0),
                                       local.getIndexAttr(0)};
      offsets[outer] = local.getIndexAttr(row);
      SmallVector<OpFoldResult> sizes{local.getIndexAttr(type.getDimSize(0)),
                                     local.getIndexAttr(type.getDimSize(1))};
      sizes[outer] = local.getIndexAttr(1);
      SmallVector<OpFoldResult> strides{local.getIndexAttr(1),
                                       local.getIndexAttr(1)};
      Value other;
      if (op.getOther()) {
        auto otherAxis = projection.axis(op.getOther());
        if (otherAxis && (*otherAxis < 0 || *otherAxis == active))
          other = projection.project(op.getOther(), local);
        else
          other = local.create<tensor::ExtractSliceOp>(
              op.getLoc(),
              RankedTensorType::get({width}, outputType.getElementType()),
              op.getOther(), offsets, sizes, strides);
      }
      auto projected = local.create<triton::LoadOp>(
          op.getLoc(), ptr, mask, other, op.getCache(), op.getEvict(),
          op.getIsVolatile());
      auto sink = local.create<UnrealizedConversionCastOp>(
          op.getLoc(), TypeRange{projected.getType()},
          ValueRange{projected.getResult()});
      local.setInsertionPoint(projected);
      if (failed(tryRewriteSegmentedLoad(projected, local, optimize))) {
        supported = false;
        break;
      }
      Value vector = sink.getInputs().front();
      local.eraseOp(sink);
      local.setInsertionPointToEnd(&scratch);
      result = local.create<tensor::InsertSliceOp>(
          op.getLoc(), vector, result, offsets, sizes, strides);
      unsigned leaves = 0;
      scratch.walk([&](triton::LoadOp) { ++leaves; });
      if (leaves > 8) {
        supported = false;
        break;
      }
    }
    if (!supported)
      continue;
    while (!scratch.empty())
      rewriter.moveOpBefore(&scratch.front(), op);
    rewriter.replaceOp(op, result);
    return success();
  }
  return failure();
}

} // namespace
LogicalResult tryRewriteSegmentedBroadcastLoad(
    triton::LoadOp op, PatternRewriter &rewriter, bool optimizeDynamicOffset) {
  if (optimizeDynamicOffset && succeeded(splitRectangle(op, rewriter)))
    return success();
  if (succeeded(lift(op, rewriter, optimizeDynamicOffset)))
    return success();
  return liftSmallOuterLoad(op, rewriter, optimizeDynamicOffset);
}
LogicalResult tryRewriteSegmentedBroadcastStore(
    triton::StoreOp op, PatternRewriter &rewriter, bool optimizeDynamicOffset) {
  if (optimizeDynamicOffset && succeeded(splitRectangle(op, rewriter)))
    return success();
  return lift(op, rewriter, optimizeDynamicOffset);
}
} // namespace TritonToStructured
