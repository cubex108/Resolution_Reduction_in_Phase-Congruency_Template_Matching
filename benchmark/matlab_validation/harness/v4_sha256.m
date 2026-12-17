function out = v4_sha256(filename)
fid=fopen(filename,'rb');
if fid<0,error('Cannot read %s',filename);end
cl=onCleanup(@() fclose(fid));
if exist('OCTAVE_VERSION','builtin')
    bytes=fread(fid,Inf,'*uint8'); out=lower(hash('sha256',char(bytes')));
else
    md=java.security.MessageDigest.getInstance('SHA-256');
    while ~feof(fid)
        bytes=fread(fid,1048576,'*uint8');
        md.update(typecast(bytes(:),'int8'));
    end
    bytes=typecast(md.digest(),'uint8');
    out=lower(reshape(dec2hex(bytes,2).',1,[]));
end
end
