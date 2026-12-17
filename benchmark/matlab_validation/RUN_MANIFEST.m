function summary=RUN_MANIFEST(manifest_path,data_root,row_indices,systems,output_dir)
% Native diagnostic evaluation for arbitrary JSONL manifest rows (1-based).
% After prepare_validation.py, run RUN_MANIFEST([],[],1:20).
% Full cohort benchmark remains Python run_baselines.py, with SQLite writer.
% Global native/toolbox failures block before per-pair records are created.
root=fileparts(mfilename('fullpath'));addpath(fullfile(root,'harness'));
addpath(fullfile(root,'author','rift_original'));
addpath(fullfile(root,'author','rift_boundary_fix'),'-begin');
addpath(fullfile(root,'author','hopc'),'-begin');
if nargin<1 || isempty(manifest_path),manifest_path=fullfile(root,'manifest_inputs','pairs.jsonl');end
if nargin<2 || isempty(data_root),data_root=fullfile(root,'manifest_inputs','data');end
if nargin<3 || isempty(row_indices),error('Specify explicit positive manifest row indices; the validation subset uses 1:20.');end
assert(all(row_indices>=1) && all(row_indices==floor(row_indices)) && numel(unique(row_indices))==numel(row_indices));
if nargin<4 || isempty(systems),systems={'NativeHOPC_MATLAB','NativeRIFT_MATLAB'};end
assert(all(ismember(systems,{'NativeHOPC_MATLAB','NativeRIFT_MATLAB'})) && numel(unique(systems))==numel(systems));
if nargin<5 || isempty(output_dir),output_dir=fullfile(root,'results',['manifest_' datestr(now,'yyyymmdd_HHMMSS')]);end
if ~exist(output_dir,'dir'),mkdir(output_dir);end
if ~exist(fullfile(output_dir,'pairs'),'dir'),mkdir(fullfile(output_dir,'pairs'));end
config=struct('manifest_sha256',v4_sha256(manifest_path),'protocol_sha256',v4_sha256(fullfile(root,'provenance','protocol_contract.json')),...
 'systems',{systems},'row_indices',sort(row_indices),'matlab_version',version,'runner_sha256',v4_sha256([mfilename('fullpath') '.m']),...
 'geometry','256; T48/T128; six offsets; 57x57 step2; NCC v2; translation votes',...
 'reference','Released nominal alignment only; no independent GT; no fitting to nominal reference');
% Hash actual algorithm/helper sources into resume identity.
source_files={'harness/ncc_v2_grid.m','harness/decode_ncc_v2.m','harness/translation_vote.m','harness/native_decode_image.m',...
 'author/hopc/denseBlockHOPC.mexw64','author/rift_original/phasecong3.m','author/rift_original/lowpassfilter.m',...
 'author/rift_original/RIFT_no_rotation_invariance.m','author/rift_boundary_fix/RIFT_descriptor_no_rotation_invariance.m'};
for i=1:numel(source_files),config.source_sha256{i}=v4_sha256(fullfile(root,strrep(source_files{i},'/',filesep)));end
config_file=fullfile(output_dir,'configuration.json');
if exist(config_file,'file')
    old=read_json_utf8(config_file);assert(strcmp(jsonencode(old),jsonencode(config)),'Resume signature differs. Use new output directory.');
else,write_json_utf8(config_file,config);end
summary=struct('scope','Arbitrary manifest native diagnostic; separate from Python full-cohort baseline database',...
 'configuration',config,'blocked',false,'planned_pairs',numel(row_indices),'completed_pairs',0,'observations',0,...
 'batch_size',1,'native_RIFT_vs_Python_equivalence',false,...
 'decoder_note','Same full 256px image correspondences reused; query centre masks; no external 512 crop; no GT assisted fit');
% Preflight each requested native interface, once. Missing toolbox is global block.
try
    if any(strcmp('NativeHOPC_MATLAB',systems))
        z=denseBlockHOPC(single(reshape(mod(1:256^2,251),256,256)),3,8,3);assert(isequal(size(z),[256 256 72]) && all(isfinite(z(:))));
    end
    if any(strcmp('NativeRIFT_MATLAB',systems))
        assert(exist('detectFASTFeatures','file')==2 && exist('matchFeatures','file')==2,...
          'Native RIFT needs Computer Vision Toolbox detectFASTFeatures/matchFeatures. Run HOPC alone or install toolbox.');
        rng(20261109,'twister');test=rand(256);[pa,pb]=RIFT_no_rotation_invariance(test,test,4,6,96);
        matchFeatures(pa.des,pb.des,'MaxRatio',1,'MatchThreshold',100);
    end
catch err
    summary.blocked=true;summary.reason=err.message;summary.action='Repair MATLAB x64 native MEX or Computer Vision Toolbox; no algorithm observation rows were fabricated.';
    write_json_utf8(fullfile(output_dir,'summary.json'),summary);disp(summary);return;
end
protocol=read_json_utf8(fullfile(root,'provenance','protocol_contract.json'));
offsets=double(protocol.offsets);templates=double(protocol.template_sizes(:)');axis=0:2:112;
fid=fopen(manifest_path,'r','n','UTF-8');assert(fid>=0);cl=onCleanup(@()fclose(fid));at=0;found=[];
while ~feof(fid)
    line=fgetl(fid);if ~ischar(line) || isempty(strtrim(line)),continue;end
    at=at+1;if ~ismember(at,row_indices),continue;end
    pair=jsondecode(line);found(end+1)=at;clock=tic;
    dest=fullfile(output_dir,'pairs',sprintf('row_%09d.json',at));
    if exist(dest,'file')
        prior=read_json_utf8(dest);assert(strcmp(prior.pair_id,pair.pair_id) && numel(prior.observations)==12*numel(systems));
        summary.completed_pairs=summary.completed_pairs+1;summary.observations=summary.observations+numel(prior.observations);continue;
    end
    rows={};failure='';detail='';source_info=struct;
    if (isfield(pair,'source_available') && ~pair.source_available) || (isfield(pair,'missing_archive_members') && ~isempty(pair.missing_archive_members))
        failure='missing_source';detail=jsonencode(pair.missing_archive_members);
    else
        try
            [a,source_info.optical]=native_decode_image(data_root,pair.optical_relpath,pair.optical_bytes,pair.optical_crc32);
            [b,source_info.sar]=native_decode_image(data_root,pair.sar_relpath,pair.sar_bytes,pair.sar_crc32);
        catch err
            failure='input_failure';detail=err.message;
        end
    end
    for si=1:numel(systems)
        system=systems{si};feature_error=failure;feature_detail=detail;feature_tic=tic;
        if isempty(feature_error)
            try
                if strcmp(system,'NativeHOPC_MATLAB')
                    da=denseBlockHOPC(single(a),3,8,3);db=denseBlockHOPC(single(b),3,8,3);
                else
                    [ka,kb]=RIFT_no_rotation_invariance(double(a),double(b),4,6,96);
                    matches=matchFeatures(ka.des,kb.des,'MaxRatio',1,'MatchThreshold',100);
                    aa=ka.kps(matches(:,1),:)-1;bb=kb.kps(matches(:,2),:)-1;
                    [bb,ids]=unique(bb,'rows');aa=aa(ids,:);
                end
            catch err,feature_error='feature_exception';feature_detail=err.message;end
        end
        feature_s=toc(feature_tic);
        for ti=1:numel(templates)
            ts=templates(ti);ss=(256-ts-112)/2;
            for oi=1:size(offsets,1)
                off=offsets(oi,:);qt=tic;
                measure='translation_consensus';if strcmp(system,'NativeHOPC_MATLAB'),measure='NCC';end
                r=struct('pair_id',pair.pair_id,'template_size',ts,'offset_y',off(1),'offset_x',off(2),...
                  'system',system,'measure',measure,'valid',false,'success3',false,'error_px',NaN,...
                  'estimated_y',NaN,'estimated_x',NaN,'status',feature_error,'elapsed_s',0,'detail',feature_detail);
                if isempty(feature_error)
                    try
                        if strcmp(system,'NativeHOPC_MATLAB')
                            start=(256-ts)/2+off;score=ncc_v2_grid(da,db,start,ts,ss+axis,ss+axis,5);
                            pred=decode_ncc_v2(score,axis);
                        else,pred=translation_vote(aa,bb,ts,off);end
                        r.valid=pred.valid;r.status=pred.status;
                        if pred.valid
                            r.estimated_y=pred.estimated_yx(1);r.estimated_x=pred.estimated_yx(2);
                            r.error_px=norm(pred.estimated_yx-(56+off));r.success3=r.error_px<3;
                        end
                    catch err,r.status='matching_exception';r.detail=err.message;end
                end
                r.elapsed_s=toc(qt)+feature_s/12;rows{end+1}=r;
            end
        end
    end
    result=struct('pair_id',pair.pair_id,'official_split',pair.official_split,'sensor',pair.sensor,'scene',pair.scene,...
      'row_index',at,'source_info',source_info,'state','complete','row_count',numel(rows),'elapsed_s',toc(clock),...
      'protocol_sha256',config.protocol_sha256,'observations',{rows});
    % Per-pair JSON is the native handoff store, not a substitute full-cohort SQLite family.
    temporary=[dest '.tmp'];write_json_utf8(temporary,result);movefile(temporary,dest,'f');
    summary.completed_pairs=summary.completed_pairs+1;summary.observations=summary.observations+numel(rows);
    fprintf('%d %s: %d rows, %.3fs\n',at,pair.pair_id,numel(rows),result.elapsed_s);
    write_json_utf8(fullfile(output_dir,'summary.json'),summary);
    if numel(found)==numel(row_indices),break;end
end
summary.missing_manifest_rows=setdiff(row_indices,found);summary.coverage_complete=isempty(summary.missing_manifest_rows);
write_json_utf8(fullfile(output_dir,'summary.json'),summary);disp(summary);
end
