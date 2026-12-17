function report=RUN_VALIDATION(case_ids)
% MATLAB R2019a. No Python required. All paths relative to this package.
% RUN_VALIDATION() runs the cases made by prepare_validation.py; optional cellstr selects ids.
root=fileparts(mfilename('fullpath'));addpath(fullfile(root,'harness'));
addpath(fullfile(root,'author','rift_original'));
addpath(fullfile(root,'author','rift_boundary_fix'),'-begin');
addpath(fullfile(root,'author','hopc'),'-begin');
manifest=read_json_utf8(fullfile(root,'package_manifest.json'));
output=fullfile(root,'results',['numerical_' datestr(now,'yyyymmdd_HHMMSS')]);
if exist(output,'dir'),output=[output '_' num2str(randi(100000))];end
mkdir(output);diary(fullfile(output,'console.txt'));cl=onCleanup(@()diary('off'));
report=struct('matlab_version',version,'computer',computer,'native_MATLAB',~exist('OCTAVE_VERSION','builtin'),...
    'started_local',datestr(now,31),'protocol_sha256',manifest.protocol_sha256,...
    'scope','Targeted cross-platform numerical checks; no full benchmark conclusion',...
    'rift_full_pipeline_equivalence_claim',false,'package_integrity',true,'native_mex_available',false);
% Verify sources AND expected inputs before execution. Excludes new results.
for i=1:numel(manifest.files)
    f=manifest.files(i);path=fullfile(root,strrep(f.path,'/',filesep));
    if ~exist(path,'file') || ~strcmp(v4_sha256(path),f.sha256)
        report.package_integrity=false;report.integrity_error=f.path;
        write_json_utf8(fullfile(output,'validation_report.json'),report);error('Package integrity failed: %s',f.path);
    end
end
n=load(fullfile(root,'inputs','numerical.mat'));
s=ncc_v2_grid(n.a,n.b,n.start_yx0,n.template_size,n.ys0,n.xs0,5);
report.helper_nonzero_origin=compare_array(s,n.expected_score,1e-10);
c=ncc_v2_grid(n.constant,n.b,n.start_yx0,n.template_size,n.ys0,n.xs0,5);
report.helper_constant_rejected=all(isnan(c(:)));
z=decode_ncc_v2(ones(57,57),0:2:112);report.helper_flat_rejected=~z.valid && strcmp(z.status,'flat_NCC');
% Global native availability failure is separate from per-image failures.
try
    d=denseBlockHOPC(single(reshape(mod(1:256^2,251),256,256)),3,8,3);
    report.native_mex_available=isequal(size(d),[256 256 72]) && all(isfinite(d(:)));
catch err
    report.native_mex_error=err.message;
end
results={};native_results={};
for ci=1:numel(manifest.cases)
    item=manifest.cases(ci);
    if nargin>0 && ~isempty(case_ids) && ~any(strcmp(item.id,case_ids)),continue;end
    fprintf('Case %d/%d: %s\n',ci,numel(manifest.cases),item.id);tick=tic;
    r=struct('id',item.id,'passed',false,'status','started');actual=struct;
    try
        x=load(fullfile(root,strrep(item.input,'/',filesep)));
        assert(isequal(size(x.a),[256 256]) && isequal(size(x.b),[256 256]));
        checks=[];
        if isfield(x,'descriptors_python_a')
            score=zeros(57,57,6,2);
            for ti=1:2
                ts=x.template_sizes(ti);ss=(256-ts-112)/2;
                for oi=1:6
                    start=(256-ts)/2+x.offsets_yx(oi,:);
                    score(:,:,oi,ti)=ncc_v2_grid(x.descriptors_python_a,x.descriptors_python_b,start,ts,ss+x.axis,ss+x.axis,5);
                end
            end
            r.python_descriptor_helper=compare_array(score,x.expected_ncc(:,:,:,:,1),1e-10);
            checks(end+1)=r.python_descriptor_helper.passed;
        end
        if report.native_mex_available
            da=denseBlockHOPC(single(x.a),3,8,3);db=denseBlockHOPC(single(x.b),3,8,3);
            if isfield(x,'descriptors_abi_a')
                r.native_descriptor_a=compare_array(da,x.descriptors_abi_a,1e-6);
                r.native_descriptor_b=compare_array(db,x.descriptors_abi_b,1e-6);
                checks=[checks,r.native_descriptor_a.passed,r.native_descriptor_b.passed];
            end
            score=zeros(57,57,6,2);est=nan(6,2,2);valid=false(6,2);
            for ti=1:2
                ts=x.template_sizes(ti);ss=(256-ts-112)/2;
                for oi=1:6
                    start=(256-ts)/2+x.offsets_yx(oi,:);
                    s=ncc_v2_grid(da,db,start,ts,ss+x.axis,ss+x.axis,5);score(:,:,oi,ti)=s;
                    pred=decode_ncc_v2(s,x.axis);est(oi,ti,:)=reshape(pred.estimated_yx,1,1,2);valid(oi,ti)=pred.valid;
                end
            end
            r.native_ncc=compare_array(score,x.expected_ncc(:,:,:,:,2),1e-7);
            r.native_endpoints=compare_array(est,reshape(x.expected_estimated_yx(:,:,2,:),6,2,2),0);
            r.native_validity_exact=isequal(valid,logical(x.expected_valid(:,:,2)));
            checks=[checks,r.native_ncc.passed,r.native_endpoints.passed,r.native_validity_exact];
            actual.native_ncc=score;actual.native_estimated_yx=est;actual.native_valid=valid;
        else
            r.native_status='blocked_native_mex';checks(end+1)=false;
        end
        % Fixed Python keypoints isolate phase/MIM/histograms from FAST differences.
        sides={'a','b'};
        for j=1:2
            side=sides{j};image=double(x.(side));
            [~,~,~,~,~,eo,~]=phasecong3(image,4,6,3,'mult',1.6,'sigmaOnf',.75,'g',3,'k',1);
            cs=zeros(256,256,6);
            for o=1:6,for scale=1:4,cs(:,:,o)=cs(:,:,o)+abs(eo{scale,o});end,end
            [~,mim]=max(cs,[],3);expected_mim=x.(['rift_mim_' side]);
            r.(['rift_mim_' side '_mismatch'])=sum(mim(:)~=double(expected_mim(:)));
            kp=x.(['rift_keypoints_' side '_xy0'])+1;
            desc=RIFT_descriptor_no_rotation_invariance(image,kp,eo,96,4,6);
            rr=compare_array(desc.des,x.(['rift_descriptors_' side]),1e-6);
            r.(['rift_descriptor_' side])=rr;
            checks=[checks,rr.passed,r.(['rift_mim_' side '_mismatch'])==0];
        end
        counts=zeros(57,57,6,2);residual=counts;est=nan(6,2,2);valid=false(6,2);
        for ti=1:2
            for oi=1:6
                [pred,cc,ee]=translation_vote(x.rift_matches_a_xy0,x.rift_matches_b_xy0,x.template_sizes(ti),x.offsets_yx(oi,:));
                counts(:,:,oi,ti)=cc;residual(:,:,oi,ti)=ee;est(oi,ti,:)=reshape(pred.estimated_yx,1,1,2);valid(oi,ti)=pred.valid;
            end
        end
        r.vote_counts=compare_array(counts,x.expected_vote_counts,0);
        r.vote_residual=compare_array(residual,x.expected_vote_residual,1e-9);
        r.vote_endpoints=compare_array(est,x.expected_vote_estimated_yx,0);
        r.vote_validity_exact=isequal(valid,logical(x.expected_vote_valid));
        checks=[checks,r.vote_counts.passed,r.vote_residual.passed,r.vote_endpoints.passed,r.vote_validity_exact];
        r.passed=all(checks);r.status='completed';actual.vote_counts=counts;actual.vote_residual=residual;
    catch err
        r.status='error';r.error_identifier=err.identifier;r.error_message=err.message;
    end
    r.elapsed_s=toc(tick);results{end+1}=r;native_results{end+1}=actual;
    report.cases=results;write_json_utf8(fullfile(output,'validation_report.json'),report);
end
report.cases=results;
report.passed=report.package_integrity && report.helper_nonzero_origin.passed && report.helper_constant_rejected && report.helper_flat_rejected && ~isempty(results) && all(cellfun(@(r)r.passed,results));
report.finished_local=datestr(now,31);
save(fullfile(output,'native_results.mat'),'native_results','-v7');
write_json_utf8(fullfile(output,'validation_report.json'),report);
fprintf('Numerical validation passed=%d. Return this entire folder: %s\n',report.passed,output);
end
