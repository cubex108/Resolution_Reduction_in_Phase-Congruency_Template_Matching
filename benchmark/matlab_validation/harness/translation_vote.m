function [r,counts,residual]=translation_vote(a,b,ts,offset_yx)
% Original image xy, ZERO BASED. No reference target coordinates in this API.
ts=double(ts);offset_yx=double(offset_yx); % R2019a int64 MAT inputs
a=double(a);b=double(b);assert(isequal(size(a),size(b)) && size(a,2)==2);
start=[(256-ts)/2+offset_yx(1),(256-ts)/2+offset_yx(2)];ss=(256-ts-112)/2;
xy=start([2 1]);
good=all(isfinite(a),2)&all(isfinite(b),2)&all(bsxfun(@ge,a,xy),2)&all(bsxfun(@lt,a,xy+ts),2)&all(b>=ss,2)&all(b<ss+ts+112,2);
target=bsxfun(@plus,b(good,:)-a(good,:),xy-ss);
counts=zeros(57,57);residual=zeros(57,57);
for iy=1:57
    for ix=1:57
        d=bsxfun(@minus,target,[(ix-1)*2,(iy-1)*2]);sq=sum(d.^2,2); inside=sq<=9;
        counts(iy,ix)=sum(inside); residual(iy,ix)=sum(sq(inside));
    end
end
best=max(counts(:));c=reshape(counts.',[],1);e=reshape(residual.',[],1);
ids=find(c==best);[~,j]=min(e(ids));[ix,iy]=ind2sub([57 57],ids(j));
r=struct('valid',best>=3,'status','insufficient_consensus','estimated_yx',[NaN NaN],...
         'author_matches',size(a,1),'support_matches',sum(good),'inlier_count',best);
if r.valid,r.status='ok';r.estimated_yx=[(iy-1)*2,(ix-1)*2];end
end
