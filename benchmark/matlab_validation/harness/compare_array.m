function r=compare_array(actual,expected,tolerance)
r=struct('passed',false,'same_shape',isequal(size(actual),size(expected)),'finite_mask_exact',false,'max_abs_diff',NaN,'tolerance',tolerance);
if ~r.same_shape,return;end
f=isfinite(actual);g=isfinite(expected);r.finite_mask_exact=isequal(f,g);
if any(f(:)&g(:)),r.max_abs_diff=max(abs(double(actual(f&g))-double(expected(f&g))));else,r.max_abs_diff=0;end
r.passed=r.finite_mask_exact && r.max_abs_diff<=tolerance;
end
