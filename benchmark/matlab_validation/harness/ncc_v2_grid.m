function score = ncc_v2_grid(a,b,start_yx0,template,ys0,xs0,interval)
% NCC v2: direct double two-pass centering, exact constants rejected.
% Generalizes the audited v2_ncc_direct to independent y/x origins and grids.
% All input positions are ZERO BASED; HWC; channels fastest when flattened.
if nargin<7, interval=5; end
template=double(template); interval=double(interval); % R2019a int64 MAT inputs
a=double(a); b=double(b);
assert(ndims(a)==3 && ndims(b)==3 && size(a,3)==size(b,3));
assert(all(isfinite(a(:))) && all(isfinite(b(:))));
p=0:interval:(template-interval); assert(~isempty(p));
ys0=double(ys0(:)'); xs0=double(xs0(:)'); start_yx0=double(start_yx0);
assert(min(ys0)>=0 && min(xs0)>=0 && max(ys0)+p(end)<size(b,1) && max(xs0)+p(end)<size(b,2));
t=permute(a(start_yx0(1)+p+1,start_yx0(2)+p+1,:),[3 2 1]); t=t(:);
score=nan(numel(ys0),numel(xs0));
if max(t)==min(t), return; end
t=t-mean(t); va=sum(t.^2); ch=size(a,3); batch=32;
for iy=1:numel(ys0)
    y=ys0(iy)+1;
    for x0=1:batch:numel(xs0)
        ids=x0:min(x0+batch-1,numel(xs0)); xx=xs0(ids)+1;
        rows=zeros(numel(t),numel(ids)); at=1;
        for py=p
            for px=p
                v=reshape(b(y+py,xx+px,:),numel(ids),ch).';
                rows(at:at+ch-1,:)=v; at=at+ch;
            end
        end
        constant=max(rows,[],1)==min(rows,[],1);
        rows=bsxfun(@minus,rows,mean(rows,1));
        den=sqrt(va*sum(rows.^2,1)); valid=~constant & den>1e-12;
        vals=nan(1,numel(ids)); vals(valid)=(t.'*rows(:,valid))./den(valid);
        score(iy,ids)=vals;
    end
end
end
