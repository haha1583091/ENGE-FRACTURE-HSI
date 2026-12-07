"""Fresh strip split and raw data audit."""
from common import *
from scipy.ndimage import label

def main():
    c=config(); root=Path(c['output_dir']); dst=root/'01_data'/'split.csv'
    if c.get('augmentation_mode')!='virtual_from_original272_v2':raise ValueError('Unsupported augmentation_mode')
    if c.get('strict_source_groups'):raise ValueError('This entry uses strip-level random splitting')
    hdr=Path(c['hdr_dir']);mask=Path(c['mask_dir']);files=sorted(hdr.glob('*.hdr'));rows=[];all_groups={};audit=[];errors=[];signatures={}
    if not files:raise FileNotFoundError(f'未找到原始HDR: {hdr}')
    names=[p.stem for p in files]
    if len(set(names))!=len(names) or any(base_name(n)!=n for n in names):raise ValueError('Original directory contains duplicate or augmented files')
    mapping=fresh_strip_mapping(names,c['split_seed']);physical={}
    originals={s:sum(v==s for v in mapping.values()) for s in ('train','val','test')}
    if originals!=c['expected_original_counts']:raise ValueError(f'原图划分数量异常: {originals}; check original directory and expected_original_counts')
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():
        try:verify_preparation(c);return
        except (DataIntegrityError,FileNotFoundError):pass
    writecsv(dst.parent/'locked_new_group_split.csv',[dict(original_group=b,split=mapping[b]) for b in sorted(mapping)])
    for i,p in enumerate(files,1):
        b=p.stem;s=mapping[b];g=physical.get(b,re.sub(r'_crop\d+$','',b,flags=re.I));mpath=mask/(b+'_falsecolor.png')
        r=dict(name=b,base=b,group=g,split=s,hdr=str(p.resolve()),mask=str(mpath.resolve()),virtual_aug=0)
        try:
            # Unknown parent names remain their own descriptive group.
            if not mpath.is_file():raise FileNotFoundError(mpath)
            a,m=aligned(r,c);valid=spectrum_valid(a);invalid_positive=int((m&~valid).sum())
            info=dict(name=b,split=s,valid_pixels=int(valid.sum()),nonfinite_pixels=int((~np.isfinite(a).all(2)).sum()),zero_spectrum_pixels=int((~np.any(a!=0,axis=2)).sum()),positive_on_invalid=invalid_positive,foreground=int(m.sum()),pixels=m.size)
            audit.append(info)
            if not valid.any() or invalid_positive:raise DataIntegrityError(f'原图存在无效正标签: {invalid_positive} pixels; 不删除或修改标签')
            signatures[b]=input_signatures(r)
            all_groups.setdefault(g,set()).add(s)
            r.update(foreground=int(m.sum()),pixels=m.size,components=int(label(m,np.ones((3,3)))[1]))
            rows.append(r)
            if s=='train':
                for j in range(1,c['expected_pairs_per_base']):rows.append(dict(r,name=f'{b}_aug{j}',virtual_aug=j))
        except Exception as e:errors.append(dict(name=b,error=repr(e)))
        if i%20==0 or i==len(files):print(f'[RAW AUDIT] {i}/{len(files)} errors={len(errors)}',flush=True)
    writecsv(dst.parent/'original_data_audit.csv',audit)
    dump(dst.parent/'audit_errors.json',errors)
    if errors:raise DataIntegrityError(f'{len(errors)} 原图审核异常，请查看 {dst.parent / "audit_errors.json"}；未启动训练。')
    counts={s:sum(r['split']==s for r in rows) for s in ('train','val','test')}
    if counts!=c['expected_split_counts']:raise ValueError(f'划分数量不符: {counts}')
    validate_split(rows)
    if c.get("strict_source_groups") and any(len(v)>1 for v in all_groups.values()):raise DataIntegrityError("Physical source group crosses split")
    if dst.exists():
        if readcsv(dst)!=[{k:str(v) for k,v in r.items()} for r in rows]:raise RuntimeError('已有锁定划分不同，请使用新结果目录')
    else:writecsv(dst,rows)
    dump(dst.parent/'audit.json',dict(protocol='source-group holdout' if c.get('strict_source_groups') else 'within-source strip holdout; NOT unseen-source evaluation',augmentation_mode=c['augmentation_mode'],counts=counts,original_counts=originals,source_groups_crossing=sum(len(v)>1 for v in all_groups.values()),base_crossing=0,split_seed=c['split_seed'],split_policy='fresh_strip_70_15_15',split_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),audit_errors=0,input_signatures=signatures))
    writecsv(dst.parent/'summary.csv',[dict(split=s,samples=counts[s],originals=originals[s],groups=len({r['group'] for r in rows if r['split']==s}),foreground_fraction=sum(r['foreground'] for r in rows if r['split']==s)/sum(r['pixels'] for r in rows if r['split']==s)) for s in counts])
    print('[LOCKED STRIP SPLIT]',counts,'crossing physical source groups',sum(len(v)>1 for v in all_groups.values()),flush=True)
    print('[VIRTUAL AUG] no historical sparse augmented HDR is read',flush=True)
if __name__=='__main__':main()
