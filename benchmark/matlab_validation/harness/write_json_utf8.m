function write_json_utf8(path,value)
fid=fopen(path,'wb');assert(fid>=0);cl=onCleanup(@()fclose(fid));
raw=unicode2native(jsonencode(value),'UTF-8');fwrite(fid,raw,'uint8');
end
