function [a,info]=native_decode_image(data_root,relpath,expected_bytes,expected_crc)
% MATLAB decoder diagnostics. Use bundled normalized MAT for strict parity.
relpath=strrep(relpath,'\','/');
assert(isempty(regexp(relpath,'(^/|^[A-Za-z]:|(^|/)\.\.(/|$))','once')),'Unsafe relative path');
path=fullfile(data_root,strrep(relpath,'/',filesep));
fid=fopen(path,'rb');assert(fid>=0,'Source missing: %s',path);cl=onCleanup(@()fclose(fid));bytes=fread(fid,Inf,'*uint8');
assert(numel(bytes)==expected_bytes,'Source byte length mismatch');
crc=java.util.zip.CRC32;crc.update(typecast(bytes(:),'int8'));actual_crc=lower(dec2hex(crc.getValue,8));
assert(strcmp(actual_crc,lower(expected_crc)),'Source CRC32 mismatch');
x=double(imread(path));shape=size(x);
if ndims(x)==3 && size(x,3)==3,x=x(:,:,1)*.299+x(:,:,2)*.587+x(:,:,3)*.114;end
assert(isequal(size(x),[256 256]) && all(isfinite(x(:))),'Expected finite 256x256 image');
lo=min(x(:));hi=max(x(:));if hi-lo<=1e-14,a=zeros(size(x),'single');else,a=single((x-lo)/(hi-lo));end
info=struct('path',relpath,'sha256',v4_sha256(path),'crc32',actual_crc,'bytes',numel(bytes),'source_shape',shape,...
 'decoder','MATLAB imread; RGB .299/.587/.114 float64 then min-max float32; JPEG may differ from Pillow',...
 'min',lo,'max',hi,'constant',hi-lo<=1e-14);
end
