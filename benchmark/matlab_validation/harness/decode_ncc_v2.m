function r=decode_ncc_v2(score,axis)
% Reference-free maximization. Row-major tie order matches Python C order.
r=struct('valid',false,'status','undefined_NCC','estimated_yx',[NaN NaN]);
f=isfinite(score); if ~any(f(:)), return; end
peak=max(score(f)); lo=min(score(f));
if peak-lo<=max([abs(peak),abs(lo),1e-300])*1e-12
    r.status='flat_NCC'; return;
end
v=reshape(score.',[],1); v(~isfinite(v))=-Inf; [~,at]=max(v);
[ix,iy]=ind2sub([size(score,2),size(score,1)],at);
r.valid=true; r.status='ok'; r.estimated_yx=double([axis(iy),axis(ix)]);
end
