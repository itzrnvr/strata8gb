#!/usr/bin/env python3
"""Issue #73: the Rust side of the prompt path through the tree (kernel table, scratch, the pass's route, its self-test).

Checked replacements on src/main.rs of the worktree; run after gen_pf_tree_kernels.py.
"""
p = 'src/main.rs'
s = open(p, encoding='utf-8').read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


# ------------------------------------------------------------------ 1. the kernel table
rep("        pub zha_pf_attend_mma: CuFunction,\n",
    "        pub zha_pf_attend_mma: CuFunction,\n"
    "        pub zha_pf_gate: CuFunction,          // issue #73: the prompt path through the tree\n"
    "        pub zha_pf_score_list: CuFunction,\n"
    "        pub zha_pf_select_list: CuFunction,\n"
    "        pub zha_pf_attend_tree: CuFunction,\n")
rep("""                zha_pf_attend_mma: {
                    // ZPF_ATTEND_SMEM_BYTES: the tile's keys and values and the block's r
                    let f = get_fn("zha_pf_attend_mma_kernel")?;
                    unsafe {
                        let _ = (cu.api.cu_func_set_attribute)(
                            f,
                            crate::cu::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            65536,
                        );
                    }
                    f
                },
""", """                zha_pf_attend_mma: {
                    // ZPF_ATTEND_SMEM_BYTES: the tile's keys and values and the block's r
                    let f = get_fn("zha_pf_attend_mma_kernel")?;
                    unsafe {
                        let _ = (cu.api.cu_func_set_attribute)(
                            f,
                            crate::cu::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            65536,
                        );
                    }
                    f
                },
                zha_pf_gate: get_fn("zha_pf_gate_kernel")?,
                zha_pf_score_list: get_fn("zha_pf_score_list_mma_kernel")?,
                zha_pf_select_list: {
                    // its dynamic shared memory is the candidates' pick values, capc floats: up to 64 KiB at the
                    // limit the option check allows, so it has the opt-in size like zha_tree_select_dec
                    let f = get_fn("zha_pf_select_list_kernel")?;
                    unsafe {
                        let _ = (cu.api.cu_func_set_attribute)(
                            f,
                            crate::cu::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            crate::engine::ZHA_SEL_SMEM_BYTES as i32,
                        );
                    }
                    f
                },
                zha_pf_attend_tree: {
                    // ZPF_ATTEND_SMEM_BYTES, as the one-level attention kernel
                    let f = get_fn("zha_pf_attend_tree_mma_kernel")?;
                    unsafe {
                        let _ = (cu.api.cu_func_set_attribute)(
                            f,
                            crate::cu::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            65536,
                        );
                    }
                    f
                },
""")

# ------------------------------------------------------------------ 2. the scratch
rep("        pub d_zha_pf_top: Option<GpuAlloc>,\n",
    "        pub d_zha_pf_top: Option<GpuAlloc>,\n"
    "        // issue #73 (the prompt path through the tree), allocated when the tree is on\n"
    "        pub d_zha_pf_score2: Option<GpuAlloc>,  // [n_head][ZHA_PF_ROWS][max_groups] f32, a pass's level-2 scores\n"
    "        pub d_zha_pf_rstar2: Option<GpuAlloc>, // the same, u8\n"
    "        pub d_zha_pf_top2: Option<GpuAlloc>,   // [n_head][ZHA_PF_ROWS] f32\n"
    "        pub d_zha_pf_gsel: Option<GpuAlloc>,   // [n_kv][ZHA_PF_TILES][max_groups] u8, 1 = expanded\n"
    "        pub d_zha_pf_glist: Option<GpuAlloc>,  // [n_kv][ZHA_PF_TILES][cap] i32, the expanded nodes a tile\n"
    "        pub d_zha_pf_clist: Option<GpuAlloc>,  // [n_kv][ZHA_PF_TILES][cap * fan] i32, their far chunks\n"
    "        pub d_zha_pf_cnts: Option<GpuAlloc>,   // [n_kv][ZHA_PF_TILES][2] i32, the two counts\n")
rep("            let zpf_chunks = ((opts.max_context + 63) / 64).clamp(1, ZHA_MAX_CHUNKS);\n",
    "            let zpf_chunks = ((opts.max_context + 63) / 64).clamp(1, ZHA_MAX_CHUNKS);\n"
    "            // issue #73 (the prompt path through the tree): with the tree on, the pass's level-1 score and rstar\n"
    "            // are indexed by candidate (the gate's chunk list), (K + forced) x F chunks a row, not every chunk of\n"
    "            // the context: 1,152 against 16,384 at 1M, 36 MiB against 503.\n"
    "            let zha_pf_tree = zha_enabled && opts.zha_tree;\n"
    "            let zpf_mg = (zpf_chunks / opts.zha_tree_g).max(1);\n"
    "            let zpf_cap = opts.zha_tree_k + ZHA_TREE_FORCED;\n"
    "            // never more room than the context has chunks: at a short context the by-candidate buffers are then\n"
    "            // no larger than the one-level route's\n"
    "            let zpf_capc = (zpf_cap * opts.zha_tree_g).min(zpf_chunks);\n"
    "            let zpf_score_stride = if zha_pf_tree { zpf_capc } else { zpf_chunks };\n")
rep("""                d_zha_pf_score: if zha_enabled {
                    Some(GpuAlloc::zero(&cu, spec.n_head * ZHA_PF_ROWS * zpf_chunks * 4)?)
                } else { None },
                d_zha_pf_rstar: if zha_enabled {
                    Some(GpuAlloc::zero(&cu, spec.n_head * ZHA_PF_ROWS * zpf_chunks)?)
                } else { None },
                d_zha_pf_top: if zha_enabled {
                    Some(GpuAlloc::zero(&cu, spec.n_head * ZHA_PF_ROWS * 4)?)
                } else { None },
""", """                d_zha_pf_score: if zha_enabled {
                    Some(GpuAlloc::zero(&cu, spec.n_head * ZHA_PF_ROWS * zpf_score_stride * 4)?)
                } else { None },
                d_zha_pf_rstar: if zha_enabled {
                    Some(GpuAlloc::zero(&cu, spec.n_head * ZHA_PF_ROWS * zpf_score_stride)?)
                } else { None },
                d_zha_pf_top: if zha_enabled {
                    Some(GpuAlloc::zero(&cu, spec.n_head * ZHA_PF_ROWS * 4)?)
                } else { None },
                d_zha_pf_score2: if zha_pf_tree {
                    Some(GpuAlloc::zero(&cu, spec.n_head * ZHA_PF_ROWS * zpf_mg * 4)?)
                } else { None },
                d_zha_pf_rstar2: if zha_pf_tree {
                    Some(GpuAlloc::zero(&cu, spec.n_head * ZHA_PF_ROWS * zpf_mg)?)
                } else { None },
                d_zha_pf_top2: if zha_pf_tree {
                    Some(GpuAlloc::zero(&cu, spec.n_head * ZHA_PF_ROWS * 4)?)
                } else { None },
                d_zha_pf_gsel: if zha_pf_tree {
                    Some(GpuAlloc::zero(&cu, spec.n_kv * ZHA_PF_TILES * zpf_mg)?)
                } else { None },
                d_zha_pf_glist: if zha_pf_tree {
                    Some(GpuAlloc::zero(&cu, spec.n_kv * ZHA_PF_TILES * zpf_cap * 4)?)
                } else { None },
                d_zha_pf_clist: if zha_pf_tree {
                    Some(GpuAlloc::zero(&cu, spec.n_kv * ZHA_PF_TILES * zpf_capc * 4)?)
                } else { None },
                d_zha_pf_cnts: if zha_pf_tree {
                    Some(GpuAlloc::zero(&cu, spec.n_kv * ZHA_PF_TILES * 2 * 4)?)
                } else { None },
""")
# the node summaries: room for 16 nodes at least, because the prompt's level-2 score kernel walks 16 nodes a step
rep("""                        Some(ZhaTreeLevel {
                            fan,
                            max_groups,
                            built_groups: 0,
                            d_khc: GpuAlloc::zero(&cu, max_groups * rcnt * spec.n_kv * (spec.head_dim / 2))?,
                            d_khs: GpuAlloc::zero(&cu, max_groups * rcnt * spec.n_kv * 4 * 2)?,
                            d_vhc: GpuAlloc::zero(&cu, max_groups * rcnt * spec.n_kv * (spec.head_dim / 2))?,
                            d_vhs: GpuAlloc::zero(&cu, max_groups * rcnt * spec.n_kv * 4 * 2)?,
                            d_bhat: GpuAlloc::zero(&cu, max_groups * rcnt * spec.n_kv * 4)?,
                        })""", """                        // issue #73: 16 nodes of room at least, because the prompt path's level-2 score kernel walks
                        // 16 nodes a step and reads the rows of a step up to the last far node's
                        let node_rows = max_groups.max(16) * rcnt * spec.n_kv;
                        Some(ZhaTreeLevel {
                            fan,
                            max_groups,
                            built_groups: 0,
                            d_khc: GpuAlloc::zero(&cu, node_rows * (spec.head_dim / 2))?,
                            d_khs: GpuAlloc::zero(&cu, node_rows * 4 * 2)?,
                            d_vhc: GpuAlloc::zero(&cu, node_rows * (spec.head_dim / 2))?,
                            d_vhs: GpuAlloc::zero(&cu, node_rows * 4 * 2)?,
                            d_bhat: GpuAlloc::zero(&cu, node_rows * 4)?,
                        })""")

# ------------------------------------------------- 2b. the tree switch's option check
_old_opt = """            if cfg.zha.is_none() {
                return Err("--zha-tree needs the ZHA index: pass --use-zha or --zha <PATH>".to_string());
            }"""
_new_opt = """            // the self-test commands load the index themselves and take no --use-zha; with the switch in the
            // environment they were refused here (4 Dec 2026: a round's CPU self-test stopped on it)
            if cfg.zha.is_none() && !cfg.self_test_cpu && !cfg.self_test_cuda {
                return Err("--zha-tree needs the ZHA index: pass --use-zha or --zha <PATH>".to_string());
            }"""
rep(_old_opt, _new_opt)

# ------------------------------------------------------------------ 3. the pass's route
rep("""                        let pf_smem = (z.max_chunks * 4).min(ZHA_SEL_SMEM_BYTES as usize) as u32;
""", """                        let pf_smem = (z.max_chunks * 4).min(ZHA_SEL_SMEM_BYTES as usize) as u32;
                        // issue #73: with the tree on the pass routes top-down (the header of the prompt-path tree kernels)
                        let pf_tree = z.tree.is_some();
                        let (pf_m2, pf_rs2, pf_tp2, pf_gsel, pf_glist, pf_clist, pf_cnts) = (
                            self.scratch.d_zha_pf_score2.as_ref().map(|a| a.ptr).unwrap_or(0),
                            self.scratch.d_zha_pf_rstar2.as_ref().map(|a| a.ptr).unwrap_or(0),
                            self.scratch.d_zha_pf_top2.as_ref().map(|a| a.ptr).unwrap_or(0),
                            self.scratch.d_zha_pf_gsel.as_ref().map(|a| a.ptr).unwrap_or(0),
                            self.scratch.d_zha_pf_glist.as_ref().map(|a| a.ptr).unwrap_or(0),
                            self.scratch.d_zha_pf_clist.as_ref().map(|a| a.ptr).unwrap_or(0),
                            self.scratch.d_zha_pf_cnts.as_ref().map(|a| a.ptr).unwrap_or(0),
                        );
""")
TREE_ROUTE = r"""                            if pf_mma && pf_tree {
                                // said once, so a round can prove the prompt path took the tree
                                static ZHA_PF_TREE_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                                if !ZHA_PF_TREE_ON.swap(true, std::sync::atomic::Ordering::Relaxed) {
                                    eprintln!("[strata8gb] full-attention prefill: the sparse prompt path through the tree (issue #73); STRATA8GB_ZHA_TREE=0 is the one-level prompt path");
                                }
                                // issue #73: the pass routes top-down (the header of the prompt-path tree kernels):
                                // 1) its level-2 scores, the one-level score kernel on the node summaries with C * F in
                                // place of C; 2) each tile's gate; 3) the candidates' level-1 scores; 4) the pick among
                                // them; 5) the attention, its tail on both levels.  With every node expanded this is the
                                // one-level route bit for bit (the self-test, 4a-quater).
                                let t = z.tree.as_ref().ok_or("ZHA prompt tree: the tree level is off")?;
                                let (fan, n_built, mg) = (t.fan, t.built_groups, t.max_groups);
                                let pf_cap = self.opts.zha_tree_k + ZHA_TREE_FORCED;
                                let pf_capc = (pf_cap * fan).min(z.max_chunks);   // the pass's buffers are sized the same way
                                {
                                    let (mut pq, mut pkhc, mut pkhs, mut pbh) =
                                        (self.scratch.d_q.ptr + (pf_t0 * n_head * dim * 4) as u64, t.d_khc.ptr, t.d_khs.ptr, t.d_bhat.ptr);
                                    let (mut psc, mut prs, mut ptp) = (pf_m2, pf_rs2, pf_tp2);
                                    let (mut nh_i, mut nkv_i, mut nr_i, mut mc_i) =
                                        (n_head as i32, n_kv as i32, pf_rows as i32, mg as i32);
                                    // recent = 0 at C * F: a node is far for a row exactly when the row sees it in
                                    // full, the gate's own rule (with the pass's 256 a node holding a row's recent
                                    // window was left unscored and read as 0)
                                    let (mut p0_i, mut rc_i, mut c_i, mut qs_f) =
                                        (pf_p0 as i64, 0i32, (z.csz * fan) as i32, qscale);
                                    self.kernels.launch(
                                        &self.cu, self.kernels.zha_pf_score_mma, (pf_tiles as u32, n_kv as u32, 1), (384, 1, 1),
                                        crate::cuda_src::ZPF_SCORE_SMEM_BYTES, self.cu.st_main,
                                        &mut [
                                            cptr(&mut pq), cptr(&mut pkhc), cptr(&mut pkhs), cptr(&mut pbh),
                                            cptr(&mut psc), cptr(&mut prs), cptr(&mut ptp),
                                            cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut nr_i), cptr(&mut mc_i),
                                            cptr(&mut p0_i), cptr(&mut rc_i), cptr(&mut c_i), cptr(&mut qs_f),
                                        ],
                                    )?;
                                }
                                {
                                    let kmin = ((pf_msel - 1 + fan - 1) / fan).max(1);
                                    let (mut ps2, mut pgsel, mut pglist, mut pclist, mut pcnts) = (pf_m2, pf_gsel, pf_glist, pf_clist, pf_cnts);
                                    let (mut nb_i, mut mg_i, mut nh_i, mut nkv_i, mut npr_i, mut p0_i) =
                                        (n_built as i32, mg as i32, n_head as i32, n_kv as i32, pf_rows as i32, pf_p0 as i64);
                                    let (mut c_i, mut rec_i, mut fan_i, mut nch_i, mut p_f) =
                                        (z.csz as i32, 256i32, fan as i32, z.built_chunks as i32, self.opts.zha_tree_p);
                                    let (mut kmin_i, mut kmax_i, mut cap_i, mut tl_i) =
                                        (kmin as i32, self.opts.zha_tree_k as i32, pf_cap as i32, pf_tiles as i32);
                                    self.kernels.launch(
                                        &self.cu, self.kernels.zha_pf_gate, (n_kv as u32, pf_tiles as u32, 1), (1024, 1, 1),
                                        0, self.cu.st_main,
                                        &mut [
                                            cptr(&mut ps2), cptr(&mut nb_i), cptr(&mut mg_i), cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut npr_i),
                                            cptr(&mut p0_i), cptr(&mut c_i), cptr(&mut rec_i), cptr(&mut fan_i), cptr(&mut nch_i), cptr(&mut p_f),
                                            cptr(&mut kmin_i), cptr(&mut kmax_i), cptr(&mut cap_i), cptr(&mut tl_i),
                                            cptr(&mut pgsel), cptr(&mut pglist), cptr(&mut pclist), cptr(&mut pcnts),
                                        ],
                                    )?;
                                }
                                {
                                    let (mut pq, mut pkhc, mut pkhs, mut pbh) =
                                        (self.scratch.d_q.ptr + (pf_t0 * n_head * dim * 4) as u64, z.d_khc.ptr, z.d_khs.ptr, z.d_bhat.ptr);
                                    let (mut pgl, mut pcn, mut psc, mut prs, mut ptp) = (pf_glist, pf_cnts, pf_m, pf_rs, pf_tp);
                                    let (mut nh_i, mut nkv_i, mut nr_i, mut capc_i) =
                                        (n_head as i32, n_kv as i32, pf_rows as i32, pf_capc as i32);
                                    let (mut p0_i, mut rc_i, mut c_i, mut f_i) = (pf_p0 as i64, 256i32, z.csz as i32, fan as i32);
                                    let (mut nch_i, mut cap_i, mut tl_i, mut qs_f) =
                                        (z.built_chunks as i32, pf_cap as i32, pf_tiles as i32, qscale);
                                    self.kernels.launch(
                                        &self.cu, self.kernels.zha_pf_score_list, (pf_tiles as u32, n_kv as u32, 1), (384, 1, 1),
                                        crate::cuda_src::ZPF_SCORE_SMEM_BYTES, self.cu.st_main,
                                        &mut [
                                            cptr(&mut pq), cptr(&mut pkhc), cptr(&mut pkhs), cptr(&mut pbh),
                                            cptr(&mut pgl), cptr(&mut pcn),
                                            cptr(&mut psc), cptr(&mut prs), cptr(&mut ptp),
                                            cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut nr_i), cptr(&mut capc_i),
                                            cptr(&mut p0_i), cptr(&mut rc_i), cptr(&mut c_i), cptr(&mut f_i),
                                            cptr(&mut nch_i), cptr(&mut cap_i), cptr(&mut tl_i), cptr(&mut qs_f),
                                        ],
                                    )?;
                                }
                                {
                                    let (mut psc, mut ptp) = (pf_m, pf_tp);
                                    let (mut plkc, mut plks, mut plvc, mut plvs) = (z.h_lkc.dev, z.h_lks.dev, z.h_lvc.dev, z.h_lvs.dev);
                                    let (mut psi, mut pcnt, mut psm) = (pf_sel, pf_cnt, pf_mask);
                                    let (mut pkc, mut pks, mut pvc, mut pvs) = (pf_kc, pf_ks, pf_vc, pf_vs);
                                    let (mut nkv_i, mut c_i, mut nr_i, mut tl_i, mut mc_i) =
                                        (n_kv as i32, z.csz as i32, pf_rows as i32, pf_tiles as i32, z.max_chunks as i32);
                                    let (mut p0_i, mut rc_i, mut bg_f, mut mnc_i, mut ms_i) =
                                        (pf_p0 as i64, 256i32, 0.04f32, 16i32, pf_msel as i32);
                                    let (mut pcl, mut pcn, mut cap_i, mut capc_i, mut f_i) =
                                        (pf_clist, pf_cnts, pf_cap as i32, pf_capc as i32, fan as i32);
                                    self.kernels.launch(
                                        &self.cu, self.kernels.zha_pf_select_list, (pf_tiles as u32, n_kv as u32, 1), (1024, 1, 1),
                                        (pf_capc * 4) as u32, self.cu.st_main,
                                        &mut [
                                            cptr(&mut psc), cptr(&mut ptp),
                                            cptr(&mut plkc), cptr(&mut plks), cptr(&mut plvc), cptr(&mut plvs),
                                            cptr(&mut psi), cptr(&mut pcnt), cptr(&mut psm),
                                            cptr(&mut pkc), cptr(&mut pks), cptr(&mut pvc), cptr(&mut pvs),
                                            cptr(&mut nkv_i), cptr(&mut c_i), cptr(&mut nr_i), cptr(&mut tl_i), cptr(&mut mc_i),
                                            cptr(&mut p0_i), cptr(&mut rc_i), cptr(&mut bg_f), cptr(&mut mnc_i), cptr(&mut ms_i),
                                            cptr(&mut pcl), cptr(&mut pcn), cptr(&mut cap_i), cptr(&mut capc_i), cptr(&mut f_i),
                                        ],
                                    )?;
                                }
                                {
                                    let (mut pq, mut pr, mut psk, mut prb) =
                                        (self.scratch.d_q.ptr + (pf_t0 * n_head * dim * 4) as u64,
                                         self.scratch.d_rel.ptr + (pf_t0 * n_head * n_rel * 4) as u64,
                                         self.scratch.d_sink.ptr + (pf_t0 * n_head * 4) as u64, lw.attn_rel_bias.gpu.ptr);
                                    let (mut pkc, mut pks, mut pvc, mut pvs) = (pf_kc, pf_ks, pf_vc, pf_vs);
                                    let (mut prk, mut prv, mut ring_i) = (z.d_recent_k.ptr, z.d_recent_v.ptr, z.recent_ring as i32);
                                    let (mut psc, mut prs, mut pvhc, mut pvhs) = (pf_m, pf_rs, z.d_vhc.ptr, z.d_vhs.ptr);
                                    let (mut psi, mut pcnt, mut psm, mut po) = (pf_sel, pf_cnt, pf_mask, self.scratch.d_attn_o.ptr + (pf_t0 * n_head * dim * 4) as u64);
                                    let (mut nh_i, mut nkv_i, mut nr_i, mut c_i, mut tl_i) =
                                        (n_head as i32, n_kv as i32, pf_rows as i32, z.csz as i32, pf_tiles as i32);
                                    let (mut mc_i, mut ms_i, mut p0_i, mut rc_i, mut ext_i, mut qs_f) =
                                        (z.max_chunks as i32, pf_msel as i32, pf_p0 as i64, 256i32, extent as i32, qscale);
                                    let (mut psc2, mut prs2, mut pvh2, mut pvs2, mut pgs, mut pgl, mut pcl, mut pcn) =
                                        (pf_m2, pf_rs2, t.d_vhc.ptr, t.d_vhs.ptr, pf_gsel, pf_glist, pf_clist, pf_cnts);
                                    let (mut nb_i, mut mg_i, mut cap_i, mut capc_i, mut f_i, mut nch_i) =
                                        (n_built as i32, mg as i32, pf_cap as i32, pf_capc as i32, fan as i32, z.built_chunks as i32);
                                    self.kernels.launch(
                                        &self.cu, self.kernels.zha_pf_attend_tree, (pf_tiles as u32, n_kv as u32, 1), (384, 1, 1),
                                        crate::cuda_src::ZPF_ATTEND_SMEM_BYTES, self.cu.st_main,
                                        &mut [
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
                                        ],
                                    )?;
                                }
                            } else if pf_mma {
                                // 1) the pass's chunk scores, one walk over the summaries on the tensor cores"""
rep("""                            if pf_mma {
                                // 1) the pass's chunk scores, one walk over the summaries on the tensor cores""", TREE_ROUTE)

open(p, 'w', encoding='utf-8', newline='\n').write(s)
print("rust side patched")
