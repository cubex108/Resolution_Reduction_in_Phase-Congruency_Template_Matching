function value=read_json_utf8(path)
fid=fopen(path,'rb');assert(fid>=0);cl=onCleanup(@()fclose(fid));
raw=fread(fid,Inf,'*uint8').';value=jsondecode(native2unicode(raw,'UTF-8'));
end
