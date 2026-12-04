#!/usr/bin/env python3
"""Issue #73: the self-test of the prompt path through the tree (4a-quater), inserted before the #43 prompt-path test."""
p = 'src/main.rs'
s = open(p, encoding='utf-8').read()

anchor = "    // 4b. Issue #43: the sparse prompt path - tile summary scoring, top-B selection, staged exact keys\n"
assert s.count(anchor) == 1
assert "4a-quater. Issue #73: the prompt path through the tree" not in s

test = r'''    // 4a-quater. Issue #73: the prompt path through the tree
    // ---------------------------------------------------------------------------------
    // A 256-row pass over 80 built chunks (5 complete nodes of 16) run by the one-level prompt route and by the tree
    // route with every node expanded, on the same summaries, leaves, ring, q, r and sink.  With F = 16 the tree route
    // takes the one-level route's steps in its order, so the far chunks' level-1 scores and best references, each
    // (head,row)'s best, the picks, the mask, the staged leaves and the attention output must be the same bit for bit.
    // Then K = 1 of the free nodes: the route runs with pruning, its lists stay inside their room, its output is
    // finite; the printed difference is the pruning's own error, not a defect.
    if zr.chunk_size == 64 && zr.refs_per_head == 4 {
        let (nh, nkv, hd, nrel, extent) = (24usize, 8usize, 128usize, 16usize, 1024usize);
        let (csz, rcnt) = (zr.chunk_size, zr.refs_per_head);
        let (rows, built, mc, mg) = (256usize, 80usize, 128usize, 16usize);
        let (fan, recent, max_sel, min_chunks, budget) = (16usize, 256i32, 16usize, 16usize, 0.04f32);
        let (pos0, ring) = (5_000i64, 640usize);
        let tiles = (rows + 63) / 64;
        let n_built = built / fan;
        let qsc = 1.0f32 / (hd as f32).sqrt();
        let cap = 100 + engine::ZHA_TREE_FORCED;
        let capc = cap * fan;
        fn lcg2(s: &mut u32) -> u32 { *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); *s }
        let mut seed = 0x8765_4321u32;
        let mut rnd_f = |s: &mut u32| -> f32 { ((lcg2(s) >> 8) & 0xffff) as f32 / 32768.0 - 1.0 };
        let up = |b: &[u8]| -> Result<DevBuf, String> { let d = DevBuf::alloc(&cu, b.len())?; d.upload_bytes(b)?; Ok(d) };
        let u16b = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let getb = |ptr: u64, n: usize| -> Result<Vec<u8>, String> { let mut v = vec![0u8; n]; cu.dtoh(&mut v, ptr)?; Ok(v) };
        let getf = |ptr: u64, n: usize| -> Result<Vec<f32>, String> { let mut v = vec![0f32; n]; cu.dtoh(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) }, ptr)?; Ok(v) };
        let geti = |ptr: u64, n: usize| -> Result<Vec<i32>, String> { let mut v = vec![0i32; n]; cu.dtoh(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) }, ptr)?; Ok(v) };
        // pseudo-random summaries in the summaries' own format, and the reference queries the nodes merge them with
        let nrows_s = mc * rcnt * nkv;
        let (mut khc, mut khs, mut vhc, mut vhs, mut bhat) =
            (vec![0u8; nrows_s * 64], vec![0u16; nrows_s * 4], vec![0u8; nrows_s * 64], vec![0u16; nrows_s * 4], vec![0f32; nrows_s]);
        for i in 0..nrows_s {
            for j in 0..64 { khc[i * 64 + j] = (lcg2(&mut seed) >> 13) as u8; vhc[i * 64 + j] = (lcg2(&mut seed) >> 13) as u8; }
            for j in 0..4 {
                khs[i * 4 + j] = quant::f32_to_f16(0.02 + 0.05 * ((lcg2(&mut seed) >> 9) & 63) as f32 / 63.0);
                vhs[i * 4 + j] = quant::f32_to_f16(0.02 + 0.05 * ((lcg2(&mut seed) >> 9) & 63) as f32 / 63.0);
            }
            bhat[i] = rnd_f(&mut seed) * 2.0;
        }
        let mut refs = vec![0f32; nkv * rcnt * hd];
        for x in refs.iter_mut() { *x = rnd_f(&mut seed) * 0.6; }
        let (d_khc, d_khs, d_vhc, d_vhs, d_bhat, d_refs) =
            (up(&khc)?, up(&u16b(&khs))?, up(&vhc)?, up(&u16b(&vhs))?, up(&f32b(&bhat))?, up(&f32b(&refs))?);
        // the nodes, built by the engine's own kernel (its merge is 4a-ter's (a))
        let nn = mg * rcnt * nkv;
        let (d_khc2, d_khs2, d_vhc2, d_vhs2, d_bhat2) =
            (DevBuf::zero(&cu, nn * 64)?, DevBuf::zero(&cu, nn * 8)?, DevBuf::zero(&cu, nn * 64)?, DevBuf::zero(&cu, nn * 8)?, DevBuf::zero(&cu, nn * 4)?);
        {
            let (mut pkc, mut pks, mut pvc, mut pvs, mut pbh, mut pre) =
                (d_khc.ptr, d_khs.ptr, d_vhc.ptr, d_vhs.ptr, d_bhat.ptr, d_refs.ptr);
            let (mut pk2, mut ps2, mut pv2, mut pvs2, mut pb2) = (d_khc2.ptr, d_khs2.ptr, d_vhc2.ptr, d_vhs2.ptr, d_bhat2.ptr);
            let (mut nkv_i, mut hd_i, mut fan_i, mut r_i, mut g0_i, mut nn_i, mut mc_i, mut mg_i) =
                (nkv as i32, hd as i32, fan as i32, rcnt as i32, 0i32, n_built as i32, mc as i32, mg as i32);
            k.launch(&cu, k.zha_tree_build, (n_built as u32, nkv as u32, 1), (128, 1, 1), (fan * rcnt * 4) as u32, cu.st_main, &mut [
                cptr(&mut pkc), cptr(&mut pks), cptr(&mut pvc), cptr(&mut pvs), cptr(&mut pbh), cptr(&mut pre),
                cptr(&mut pk2), cptr(&mut ps2), cptr(&mut pv2), cptr(&mut pvs2), cptr(&mut pb2),
                cptr(&mut nkv_i), cptr(&mut hd_i), cptr(&mut fan_i), cptr(&mut r_i), cptr(&mut g0_i), cptr(&mut nn_i),
                cptr(&mut mc_i), cptr(&mut mg_i),
            ])?;
            cu.sync().map_err(|e| format!("after zha_tree_build: {}", e))?;
        }
        // the pass's queries, relative biases and sinks; the ring (Q8_0 rows); the leaves of every built token
        let mut q = vec![0f32; rows * nh * hd];
        let mut rel = vec![0f32; rows * nh * nrel];
        let mut sink = vec![0f32; rows * nh];
        let mut rb = vec![0f32; extent * nrel];
        for x in q.iter_mut() { *x = rnd_f(&mut seed) * 0.7; }
        for x in rel.iter_mut() { *x = rnd_f(&mut seed) * 0.3; }
        for x in sink.iter_mut() { *x = rnd_f(&mut seed) * 0.05; }
        for x in rb.iter_mut() { *x = rnd_f(&mut seed) * 0.2; }
        let (d_q, d_rel, d_sink, d_rb) = (up(&f32b(&q))?, up(&f32b(&rel))?, up(&f32b(&sink))?, up(&f32b(&rb))?);
        let rk_b = nkv * 128 + nkv * 8;
        let mut rkb = vec![0u8; ring * rk_b];
        for c in 0..ring {
            for i in 0..nkv * 128 { rkb[c * rk_b + i] = (lcg2(&mut seed) >> 24) as u8; }
            for i in 0..nkv * 4 { rkb[c * rk_b + nkv * 128 + i * 2..c * rk_b + nkv * 128 + i * 2 + 2].copy_from_slice(&quant::f32_to_f16(0.01).to_le_bytes()); }
        }
        let (d_rk, d_rv) = (up(&rkb)?, up(&rkb)?);
        let tokn = built * csz;
        let mut lkc = vec![0u8; tokn * nkv * 64];
        let mut lks = vec![0u8; tokn * nkv * 8];
        let mut lvc = vec![0u8; tokn * nkv * 64];
        let mut lvs = vec![0u8; tokn * nkv * 8];
        for t in 0..tokn * nkv {
            for j in 0..64 { lkc[t * 64 + j] = (lcg2(&mut seed) >> 13) as u8; lvc[t * 64 + j] = (lcg2(&mut seed) >> 13) as u8; }
            for j in 0..4 {
                lks[t * 8 + j * 2..t * 8 + j * 2 + 2].copy_from_slice(&quant::f32_to_f16(0.03 + 0.04 * j as f32).to_le_bytes());
                lvs[t * 8 + j * 2..t * 8 + j * 2 + 2].copy_from_slice(&quant::f32_to_f16(0.03 + 0.04 * j as f32).to_le_bytes());
            }
        }
        let (lk_h, lk_d) = cu.alloc_pinned(lkc.len())?;
        let (lks_h, lks_d) = cu.alloc_pinned(lks.len())?;
        let (lvc_h, lvc_d) = cu.alloc_pinned(lvc.len())?;
        let (lvs_h, lvs_d) = cu.alloc_pinned(lvs.len())?;
        unsafe {
            std::ptr::copy_nonoverlapping(lkc.as_ptr(), lk_h as *mut u8, lkc.len());
            std::ptr::copy_nonoverlapping(lks.as_ptr(), lks_h as *mut u8, lks.len());
            std::ptr::copy_nonoverlapping(lvc.as_ptr(), lvc_h as *mut u8, lvc.len());
            std::ptr::copy_nonoverlapping(lvs.as_ptr(), lvs_h as *mut u8, lvs.len());
        }
        // zeroed: a route writes only the picks' slots and the far chunks' scores
        // a pick stages its C tokens: 64 bytes of codes and 8 of scales a token (the engine's d_zha_pf_kc sizes).  The
        // first version of this test sized them a token a pick, 64x too small: both routes' staging wrote past them,
        // and the counts of the gate and the attention kernel's lists were garbage on the card.
        let st_bytes = [nkv * tiles * max_sel * csz * 64, nkv * tiles * max_sel * csz * 8, nkv * tiles * max_sel * csz * 64, nkv * tiles * max_sel * csz * 8];
        let mk_st = || -> Result<[DevBuf; 4], String> {
            Ok([DevBuf::zero(&cu, st_bytes[0])?, DevBuf::zero(&cu, st_bytes[1])?, DevBuf::zero(&cu, st_bytes[2])?, DevBuf::zero(&cu, st_bytes[3])?])
        };
        let (s1, r1, t1) = (DevBuf::zero(&cu, nh * rows * mc * 4)?, DevBuf::zero(&cu, nh * rows * mc)?, DevBuf::zero(&cu, nh * rows * 4)?);
        let (sel1, cnt1, msk1) = (DevBuf::zero(&cu, nkv * tiles * max_sel * 4)?, DevBuf::zero(&cu, nkv * tiles * 4)?, DevBuf::zero(&cu, nkv * tiles * mc)?);
        let (st1, o1) = (mk_st()?, DevBuf::zero(&cu, rows * nh * hd * 4)?);
        let (s2, r2, t2) = (DevBuf::zero(&cu, nh * rows * mg * 4)?, DevBuf::zero(&cu, nh * rows * mg)?, DevBuf::zero(&cu, nh * rows * 4)?);
        let (sc2, rs2, tp2) = (DevBuf::zero(&cu, nh * rows * capc * 4)?, DevBuf::zero(&cu, nh * rows * capc)?, DevBuf::zero(&cu, nh * rows * 4)?);
        let (sel2, cnt2, msk2) = (DevBuf::zero(&cu, nkv * tiles * max_sel * 4)?, DevBuf::zero(&cu, nkv * tiles * 4)?, DevBuf::zero(&cu, nkv * tiles * mc)?);
        let (st2, o2) = (mk_st()?, DevBuf::zero(&cu, rows * nh * hd * 4)?);
        let (sc3, rs3, tp3) = (DevBuf::zero(&cu, nh * rows * capc * 4)?, DevBuf::zero(&cu, nh * rows * capc)?, DevBuf::zero(&cu, nh * rows * 4)?);
        let (sel3, cnt3, msk3) = (DevBuf::zero(&cu, nkv * tiles * max_sel * 4)?, DevBuf::zero(&cu, nkv * tiles * 4)?, DevBuf::zero(&cu, nkv * tiles * mc)?);
        let (st3, o3) = (mk_st()?, DevBuf::zero(&cu, rows * nh * hd * 4)?);
        let (d_gsel, d_glist, d_clist, d_cnts) =
            (DevBuf::zero(&cu, nkv * tiles * mg)?, DevBuf::zero(&cu, nkv * tiles * cap * 4)?, DevBuf::zero(&cu, nkv * tiles * capc * 4)?, DevBuf::zero(&cu, nkv * tiles * 2 * 4)?);

        // the engine's launches of a pass.  zha_pf_score_mma_kernel serves both levels: the nodes with C * F in place of C
        let score_chunks = |mut psc: u64, mut prs: u64, mut ptp: u64, kc: u64, ks: u64, bh: u64, mch: i32, cbig: i32, rec: i32| -> Result<(), String> {
            let (mut pq, mut pkc, mut pks, mut pbh) = (d_q.ptr, kc, ks, bh);
            let (mut nh_i, mut nkv_i, mut nr_i, mut mc_i) = (nh as i32, nkv as i32, rows as i32, mch);
            let (mut p0_i, mut rc_i, mut c_i, mut qs_f) = (pos0, rec, cbig, qsc);
            k.launch(&cu, k.zha_pf_score_mma, (tiles as u32, nkv as u32, 1), (384, 1, 1),
                     crate::cuda_src::ZPF_SCORE_SMEM_BYTES, cu.st_main, &mut [
                cptr(&mut pq), cptr(&mut pkc), cptr(&mut pks), cptr(&mut pbh),
                cptr(&mut psc), cptr(&mut prs), cptr(&mut ptp),
                cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut nr_i), cptr(&mut mc_i),
                cptr(&mut p0_i), cptr(&mut rc_i), cptr(&mut c_i), cptr(&mut qs_f),
            ])?;
            cu.sync().map_err(|e| format!("after zha_pf_score_mma: {}", e))
        };
        let score_list = |mut psc: u64, mut prs: u64, mut ptp: u64| -> Result<(), String> {
            let (mut pq, mut pkc, mut pks, mut pbh) = (d_q.ptr, d_khc.ptr, d_khs.ptr, d_bhat.ptr);
            let (mut pgl, mut pcn) = (d_glist.ptr, d_cnts.ptr);
            let (mut nh_i, mut nkv_i, mut nr_i, mut capc_i) = (nh as i32, nkv as i32, rows as i32, capc as i32);
            let (mut p0_i, mut rc_i, mut c_i, mut f_i) = (pos0, recent, csz as i32, fan as i32);
            let (mut nch_i, mut cap_i, mut tl_i, mut qs_f) = (built as i32, cap as i32, tiles as i32, qsc);
            k.launch(&cu, k.zha_pf_score_list, (tiles as u32, nkv as u32, 1), (384, 1, 1),
                     crate::cuda_src::ZPF_SCORE_SMEM_BYTES, cu.st_main, &mut [
                cptr(&mut pq), cptr(&mut pkc), cptr(&mut pks), cptr(&mut pbh),
                cptr(&mut pgl), cptr(&mut pcn),
                cptr(&mut psc), cptr(&mut prs), cptr(&mut ptp),
                cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut nr_i), cptr(&mut capc_i),
                cptr(&mut p0_i), cptr(&mut rc_i), cptr(&mut c_i), cptr(&mut f_i),
                cptr(&mut nch_i), cptr(&mut cap_i), cptr(&mut tl_i), cptr(&mut qs_f),
            ])?;
            cu.sync().map_err(|e| format!("after zha_pf_score_list: {}", e))
        };
        let gate = |kmax: usize, pp: f32| -> Result<(), String> {
            let kmin = ((max_sel - 1 + fan - 1) / fan).max(1);
            let (mut ps2, mut pgsel, mut pglist, mut pclist, mut pcnts) = (s2.ptr, d_gsel.ptr, d_glist.ptr, d_clist.ptr, d_cnts.ptr);
            let (mut nb_i, mut mg_i, mut nh_i, mut nkv_i, mut npr_i, mut p0_i) =
                (n_built as i32, mg as i32, nh as i32, nkv as i32, rows as i32, pos0);
            let (mut c_i, mut rec_i, mut fan_i, mut nch_i, mut p_f) = (csz as i32, recent, fan as i32, built as i32, pp);
            let (mut kmin_i, mut kmax_i, mut cap_i, mut tl_i) = (kmin as i32, kmax as i32, cap as i32, tiles as i32);
            k.launch(&cu, k.zha_pf_gate, (nkv as u32, tiles as u32, 1), (1024, 1, 1), 0, cu.st_main, &mut [
                cptr(&mut ps2), cptr(&mut nb_i), cptr(&mut mg_i), cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut npr_i),
                cptr(&mut p0_i), cptr(&mut c_i), cptr(&mut rec_i), cptr(&mut fan_i), cptr(&mut nch_i), cptr(&mut p_f),
                cptr(&mut kmin_i), cptr(&mut kmax_i), cptr(&mut cap_i), cptr(&mut tl_i),
                cptr(&mut pgsel), cptr(&mut pglist), cptr(&mut pclist), cptr(&mut pcnts),
            ])?;
            cu.sync().map_err(|e| format!("after zha_pf_gate: {}", e))
        };
        let select_chunks = |psc: u64, ptp: u64, psi: u64, pcnt: u64, psm: u64, sk: &[DevBuf; 4]| -> Result<(), String> {
            let (mut psc, mut ptp) = (psc, ptp);
            let (mut plkc, mut plks, mut plvc, mut plvs) = (lk_d, lks_d, lvc_d, lvs_d);
            let (mut psi, mut pcnt, mut psm) = (psi, pcnt, psm);
            let (mut pkc, mut pks, mut pvc, mut pvs) = (sk[0].ptr, sk[1].ptr, sk[2].ptr, sk[3].ptr);
            let (mut nkv_i, mut c_i, mut nr_i, mut tl_i, mut mc_i) = (nkv as i32, csz as i32, rows as i32, tiles as i32, mc as i32);
            let (mut p0_i, mut rc_i, mut bg_f, mut mnc_i, mut ms_i) = (pos0, recent, budget, min_chunks as i32, max_sel as i32);
            k.launch(&cu, k.zha_pf_select, (tiles as u32, nkv as u32, 1), (1024, 1, 1), (mc * 4) as u32, cu.st_main, &mut [
                cptr(&mut psc), cptr(&mut ptp),
                cptr(&mut plkc), cptr(&mut plks), cptr(&mut plvc), cptr(&mut plvs),
                cptr(&mut psi), cptr(&mut pcnt), cptr(&mut psm),
                cptr(&mut pkc), cptr(&mut pks), cptr(&mut pvc), cptr(&mut pvs),
                cptr(&mut nkv_i), cptr(&mut c_i), cptr(&mut nr_i), cptr(&mut tl_i), cptr(&mut mc_i),
                cptr(&mut p0_i), cptr(&mut rc_i), cptr(&mut bg_f), cptr(&mut mnc_i), cptr(&mut ms_i),
            ])?;
            cu.sync().map_err(|e| format!("after zha_pf_select: {}", e))
        };
        let select_list = |psc: u64, ptp: u64, psi: u64, pcnt: u64, psm: u64, sk: &[DevBuf; 4]| -> Result<(), String> {
            let (mut psc, mut ptp) = (psc, ptp);
            let (mut plkc, mut plks, mut plvc, mut plvs) = (lk_d, lks_d, lvc_d, lvs_d);
            let (mut psi, mut pcnt, mut psm) = (psi, pcnt, psm);
            let (mut pkc, mut pks, mut pvc, mut pvs) = (sk[0].ptr, sk[1].ptr, sk[2].ptr, sk[3].ptr);
            let (mut nkv_i, mut c_i, mut nr_i, mut tl_i, mut mc_i) = (nkv as i32, csz as i32, rows as i32, tiles as i32, mc as i32);
            let (mut p0_i, mut rc_i, mut bg_f, mut mnc_i, mut ms_i) = (pos0, recent, budget, min_chunks as i32, max_sel as i32);
            let (mut pcl, mut pcn, mut cap_i, mut capc_i, mut f_i) = (d_clist.ptr, d_cnts.ptr, cap as i32, capc as i32, fan as i32);
            k.launch(&cu, k.zha_pf_select_list, (tiles as u32, nkv as u32, 1), (1024, 1, 1), (capc * 4) as u32, cu.st_main, &mut [
                cptr(&mut psc), cptr(&mut ptp),
                cptr(&mut plkc), cptr(&mut plks), cptr(&mut plvc), cptr(&mut plvs),
                cptr(&mut psi), cptr(&mut pcnt), cptr(&mut psm),
                cptr(&mut pkc), cptr(&mut pks), cptr(&mut pvc), cptr(&mut pvs),
                cptr(&mut nkv_i), cptr(&mut c_i), cptr(&mut nr_i), cptr(&mut tl_i), cptr(&mut mc_i),
                cptr(&mut p0_i), cptr(&mut rc_i), cptr(&mut bg_f), cptr(&mut mnc_i), cptr(&mut ms_i),
                cptr(&mut pcl), cptr(&mut pcn), cptr(&mut cap_i), cptr(&mut capc_i), cptr(&mut f_i),
            ])?;
            cu.sync().map_err(|e| format!("after zha_pf_select_list: {}", e))
        };
        let attend_one = |mut psc: u64, mut prs: u64, mut psi: u64, mut pcnt: u64, mut psm: u64, sk: &[DevBuf; 4], mut po: u64| -> Result<(), String> {
            let (mut pq, mut pr, mut psk, mut prb) = (d_q.ptr, d_rel.ptr, d_sink.ptr, d_rb.ptr);
            let (mut pkc, mut pks, mut pvc, mut pvs) = (sk[0].ptr, sk[1].ptr, sk[2].ptr, sk[3].ptr);
            let (mut prk, mut prv, mut ring_i) = (d_rk.ptr, d_rv.ptr, ring as i32);
            let (mut pvhc, mut pvhs) = (d_vhc.ptr, d_vhs.ptr);
            let (mut nh_i, mut nkv_i, mut nr_i, mut c_i, mut tl_i) = (nh as i32, nkv as i32, rows as i32, csz as i32, tiles as i32);
            let (mut mc_i, mut ms_i, mut p0_i, mut rc_i, mut ext_i, mut qs_f) = (mc as i32, max_sel as i32, pos0, recent, extent as i32, qsc);
            k.launch(&cu, k.zha_pf_attend_mma, (tiles as u32, nkv as u32, 1), (384, 1, 1),
                     crate::cuda_src::ZPF_ATTEND_SMEM_BYTES, cu.st_main, &mut [
                cptr(&mut pq), cptr(&mut pr), cptr(&mut psk), cptr(&mut prb),
                cptr(&mut pkc), cptr(&mut pks), cptr(&mut pvc), cptr(&mut pvs),
                cptr(&mut prk), cptr(&mut prv), cptr(&mut ring_i),
                cptr(&mut psc), cptr(&mut prs), cptr(&mut pvhc), cptr(&mut pvhs),
                cptr(&mut psi), cptr(&mut pcnt), cptr(&mut psm), cptr(&mut po),
                cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut nr_i), cptr(&mut c_i),
                cptr(&mut tl_i), cptr(&mut mc_i), cptr(&mut ms_i),
                cptr(&mut p0_i), cptr(&mut rc_i), cptr(&mut ext_i), cptr(&mut qs_f),
            ])?;
            cu.sync().map_err(|e| format!("after zha_pf_attend_mma: {}", e))
        };
        let attend_tree = |mut psc: u64, mut prs: u64, mut psi: u64, mut pcnt: u64, mut psm: u64, sk: &[DevBuf; 4], mut po: u64| -> Result<(), String> {
            let (mut pq, mut pr, mut psk, mut prb) = (d_q.ptr, d_rel.ptr, d_sink.ptr, d_rb.ptr);
            let (mut pkc, mut pks, mut pvc, mut pvs) = (sk[0].ptr, sk[1].ptr, sk[2].ptr, sk[3].ptr);
            let (mut prk, mut prv, mut ring_i) = (d_rk.ptr, d_rv.ptr, ring as i32);
            let (mut pvhc, mut pvhs) = (d_vhc.ptr, d_vhs.ptr);
            let (mut nh_i, mut nkv_i, mut nr_i, mut c_i, mut tl_i) = (nh as i32, nkv as i32, rows as i32, csz as i32, tiles as i32);
            let (mut mc_i, mut ms_i, mut p0_i, mut rc_i, mut ext_i, mut qs_f) = (mc as i32, max_sel as i32, pos0, recent, extent as i32, qsc);
            let (mut psc2, mut prs2, mut pvh2, mut pvs2, mut pgs, mut pgl, mut pcl, mut pcn) =
                (s2.ptr, r2.ptr, d_vhc2.ptr, d_vhs2.ptr, d_gsel.ptr, d_glist.ptr, d_clist.ptr, d_cnts.ptr);
            let (mut nb_i, mut mg_i, mut cap_i, mut capc_i, mut f_i, mut nch_i) =
                (n_built as i32, mg as i32, cap as i32, capc as i32, fan as i32, built as i32);
            k.launch(&cu, k.zha_pf_attend_tree, (tiles as u32, nkv as u32, 1), (384, 1, 1),
                     crate::cuda_src::ZPF_ATTEND_SMEM_BYTES, cu.st_main, &mut [
                cptr(&mut pq), cptr(&mut pr), cptr(&mut psk), cptr(&mut prb),
                cptr(&mut pkc), cptr(&mut pks), cptr(&mut pvc), cptr(&mut pvs),
                cptr(&mut prk), cptr(&mut prv), cptr(&mut ring_i),
                cptr(&mut psc), cptr(&mut prs), cptr(&mut pvhc), cptr(&mut pvhs),
                cptr(&mut psi), cptr(&mut pcnt), cptr(&mut psm), cptr(&mut po),
                cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut nr_i), cptr(&mut c_i),
                cptr(&mut tl_i), cptr(&mut mc_i), cptr(&mut ms_i),
                cptr(&mut p0_i), cptr(&mut rc_i), cptr(&mut ext_i), cptr(&mut qs_f),
                cptr(&mut psc2), cptr(&mut prs2), cptr(&mut pvh2), cptr(&mut pvs2),
                cptr(&mut pgs), cptr(&mut pgl), cptr(&mut pcl), cptr(&mut pcn),
                cptr(&mut nb_i), cptr(&mut mg_i), cptr(&mut cap_i), cptr(&mut capc_i),
                cptr(&mut f_i), cptr(&mut nch_i),
            ])?;
            cu.sync().map_err(|e| format!("after zha_pf_attend_tree: {}", e))
        };
        // a diagnostic: the gate's two counts of every (group, tile) on one line
        let show_counts = |when: &str| -> Result<(), String> {
            let c = geti(d_cnts.ptr, nkv * tiles * 2)?;
            let mut line = String::new();
            for b in 0..nkv * tiles { line.push_str(&format!("{}/{} ", c[2 * b], c[2 * b + 1])); }
            println!("CUDA ZHA prompt tree, counts after {}: {}", when, line);
            Ok(())
        };
        let far_of = |tt: usize| -> i64 {
            let own = pos0 + tt as i64;
            let fr = std::cmp::max(1, own + 1 - recent as i64) / csz as i64 * csz as i64;
            fr / csz as i64 - 1
        };

        // the one-level route
        score_chunks(s1.ptr, r1.ptr, t1.ptr, d_khc.ptr, d_khs.ptr, d_bhat.ptr, mc as i32, csz as i32, recent)?;
        select_chunks(s1.ptr, t1.ptr, sel1.ptr, cnt1.ptr, msk1.ptr, &st1)?;
        attend_one(s1.ptr, r1.ptr, sel1.ptr, cnt1.ptr, msk1.ptr, &st1, o1.ptr)?;
        // the tree route, every node expanded (K = 100 of 5)
        // recent = 0 at C * F: a node is far for a row exactly when its last key is at or before the row, the gate's own
        // rule; with the pass's 256 a node that holds the row's recent window was left unscored and read as 0
        score_chunks(s2.ptr, r2.ptr, t2.ptr, d_khc2.ptr, d_khs2.ptr, d_bhat2.ptr, mg as i32, (csz * fan) as i32, 0i32)?;
        gate(100, 1.0)?;
        show_counts("the gate")?;
        score_list(sc2.ptr, rs2.ptr, tp2.ptr)?;
        show_counts("the candidates' scores")?;
        select_list(sc2.ptr, tp2.ptr, sel2.ptr, cnt2.ptr, msk2.ptr, &st2)?;
        show_counts("the pick")?;
        attend_tree(sc2.ptr, rs2.ptr, sel2.ptr, cnt2.ptr, msk2.ptr, &st2, o2.ptr)?;
        show_counts("the attention")?;
        let (a_sc, a_rs, a_tp) = (getf(s1.ptr, nh * rows * mc)?, getb(r1.ptr, nh * rows * mc)?, getf(t1.ptr, nh * rows)?);
        let (b_sc, b_rs, b_tp) = (getf(sc2.ptr, nh * rows * capc)?, getb(rs2.ptr, nh * rows * capc)?, getf(tp2.ptr, nh * rows)?);
        let g_cnts = geti(d_cnts.ptr, nkv * tiles * 2)?;
        let g_cl = geti(d_clist.ptr, nkv * tiles * capc)?;
        let g_gl = geti(d_glist.ptr, nkv * tiles * cap)?;
        let (mut sc_off, mut sc_n, mut sc_first, mut list_bad) = (0usize, 0usize, String::new(), 0usize);
        for g in 0..nkv {
            for tile in 0..tiles {
                let at0 = (g * tiles + tile) * 2;
                let (ng, nc) = (g_cnts[at0] as usize, g_cnts[at0 + 1] as usize);
                let nf_last = far_of(std::cmp::min(rows, (tile + 1) * 64) - 1);
                if ng != n_built || nc != nf_last as usize { list_bad += 1; }
                for j in 0..ng.min(cap) { if g_gl[(g * tiles + tile) * cap + j] != j as i32 { list_bad += 1; } }
                for i in 0..nc.min(capc) {
                    let c = g_cl[(g * tiles + tile) * capc + i];
                    if c != 1 + i as i32 { list_bad += 1; }
                    for tt in tile * 64..std::cmp::min(rows, (tile + 1) * 64) {
                        if (c as i64) > far_of(tt) { continue; }
                        for p in 0..3 {
                            let h = g * 3 + p;
                            let (x, y) = (a_sc[(h * rows + tt) * mc + c as usize], b_sc[(h * rows + tt) * capc + i]);
                            let (xr, yr) = (a_rs[(h * rows + tt) * mc + c as usize], b_rs[(h * rows + tt) * capc + i]);
                            sc_n += 1;
                            if x.to_bits() != y.to_bits() || xr != yr {
                                sc_off += 1;
                                if sc_first.is_empty() { sc_first = format!("head {} row {} chunk {}: {:.9e} against {:.9e}, rstar {} against {}", h, tt, c, y, x, yr, xr); }
                            }
                        }
                    }
                }
            }
        }
        let top_same = (0..nh * rows).all(|i| a_tp[i].to_bits() == b_tp[i].to_bits());
        let (i1, c1, i2, c2) = (geti(sel1.ptr, nkv * tiles * max_sel)?, geti(cnt1.ptr, nkv * tiles)?, geti(sel2.ptr, nkv * tiles * max_sel)?, geti(cnt2.ptr, nkv * tiles)?);
        let mut picks_bad = 0usize;
        for gt in 0..nkv * tiles {
            let (n1, n2) = (c1[gt] as usize, c2[gt] as usize);
            if n1 != n2 || n1 > max_sel || i1[gt * max_sel..gt * max_sel + n1] != i2[gt * max_sel..gt * max_sel + n2] { picks_bad += 1; }
        }
        let mask_same = getb(msk1.ptr, nkv * tiles * mc)? == getb(msk2.ptr, nkv * tiles * mc)?;
        let staged_same = (0..4).all(|j| getb(st1[j].ptr, st1[j].bytes).unwrap_or_default() == getb(st2[j].ptr, st2[j].bytes).unwrap_or_default());
        let (oa, ob) = (getf(o1.ptr, rows * nh * hd)?, getf(o2.ptr, rows * nh * hd)?);
        let mut dout = 0.0f32;
        let mut out_bits_same = true;
        for i in 0..oa.len() {
            dout = dout.max((oa[i] - ob[i]).abs());
            if oa[i].to_bits() != ob[i].to_bits() { out_bits_same = false; }
        }
        let ok1 = sc_off == 0 && list_bad == 0 && top_same && picks_bad == 0 && mask_same && staged_same && out_bits_same;
        println!("CUDA ZHA prompt tree (issue #73), every node expanded: {} nodes, {} rows, {} tiles: far-chunk scores and rstar identical: {} ({} of {} differ{}); lists as expected: {}; best references identical: {}; picks, mask, staged leaves identical: {}; attention output identical to the bit: {} -> {}",
            n_built, rows, tiles, if sc_off == 0 { "yes" } else { "NO" }, sc_off, sc_n,
            if sc_first.is_empty() { String::new() } else { format!(" (first: {})", sc_first) },
            if list_bad == 0 { "yes" } else { "NO" }, if top_same { "yes" } else { "NO" },
            if picks_bad == 0 && mask_same && staged_same { "yes" } else { "NO" }, if out_bits_same { "yes" } else { "NO" },
            if ok1 { "ok" } else { "FAIL" });

        // the tree route with pruning: K = 1 of the free nodes
        gate(1, 1.0)?;
        score_list(sc3.ptr, rs3.ptr, tp3.ptr)?;
        select_list(sc3.ptr, tp3.ptr, sel3.ptr, cnt3.ptr, msk3.ptr, &st3)?;
        attend_tree(sc3.ptr, rs3.ptr, sel3.ptr, cnt3.ptr, msk3.ptr, &st3, o3.ptr)?;
        let (g_cnts, g_cl) = (geti(d_cnts.ptr, nkv * tiles * 2)?, geti(d_clist.ptr, nkv * tiles * capc)?);
        let (mut ng_lo, mut ng_hi, mut nc_lo, mut nc_hi, mut nf_lo, mut nf_hi, mut room_bad) = (cap, 0usize, capc, 0usize, built, 0usize, 0usize);
        for g in 0..nkv {
            for tile in 0..tiles {
                let at0 = (g * tiles + tile) * 2;
                let (ng, nc) = (g_cnts[at0] as usize, g_cnts[at0 + 1] as usize);
                let nf_last = far_of(std::cmp::min(rows, (tile + 1) * 64) - 1) as usize;
                ng_lo = ng_lo.min(ng); ng_hi = ng_hi.max(ng); nc_lo = nc_lo.min(nc); nc_hi = nc_hi.max(nc);
                nf_lo = nf_lo.min(nf_last); nf_hi = nf_hi.max(nf_last);
                if ng == 0 || ng > cap || nc == 0 || nc > capc { room_bad += 1; }
                for i in 0..nc { let c = g_cl[(g * tiles + tile) * capc + i]; if c < 1 || c > nf_last as i32 || (i > 0 && c <= g_cl[(g * tiles + tile) * capc + i - 1]) { room_bad += 1; } }
            }
        }
        let oc = getf(o3.ptr, rows * nh * hd)?;
        let finite = oc.iter().all(|x| x.is_finite());
        let mut dprune = 0.0f32;
        for i in 0..oc.len() { dprune = dprune.max((oc[i] - oa[i]).abs()); }
        let ok2 = room_bad == 0 && finite && nc_hi < nf_hi;
        println!("CUDA ZHA prompt tree (issue #73), K = 1 of the free nodes: {} to {} nodes expanded of {}, {} to {} candidates of {} to {} far chunks a tile; lists inside their room and ascending: {}; output finite: {}; max |pruned - one level| {:.3} (the pruning's own error) -> {}",
            ng_lo, ng_hi, n_built, nc_lo, nc_hi, nf_lo, nf_hi, if room_bad == 0 { "yes" } else { "NO" }, if finite { "yes" } else { "NO" }, dprune,
            if ok2 { "ok" } else { "FAIL" });
        cu.free_pinned(lk_h);
        cu.free_pinned(lks_h);
        cu.free_pinned(lvc_h);
        cu.free_pinned(lvs_h);
        if !(ok1 && ok2) { return Err("ZHA prompt tree (issue #73) self-test failed".to_string()); }
    }

'''
s = s.replace(anchor, test + anchor)
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print("self-test inserted:", len(test.splitlines()), "lines")
