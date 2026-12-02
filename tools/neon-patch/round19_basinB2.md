edit
more_vert
Phase 2 Part B2 — BasinKV Host/NVMe Offload Integration (--use-basin, 1M Addressing, Async PCIe Promotion, Self-Test, & 32K–1M Benchmark Ladder)
Edit 1 — RunOptions + BasinLayerCache + VisitKv::Basin + EngineScratch::d_basin_scores

Mechanism: Adds BasinLayerCache (fixed GPU working-set slab [n_kv, w_blocks, 64], Quest/Sphere GPU index up to 16,384 blocks = 1,048,576 tokens, pinned WHT-INT4 host RAM capped by --basin-host-mib with optional Win32 NvmeStore spill, and zero-sync rollback eviction reusing zha_cache_evict_from), plus 512 KB shared GPU score buffer d_basin_scores.

Anchor (in mod engine -> RunOptions struct & Default):

code
Rust
download
content_copy
expand_less
pub prefill_batch: usize,
        pub parity_dump: bool,
    }

    impl Default for RunOptions {

Replacement:

code
Rust
download
content_copy
expand_less
pub prefill_batch: usize,
        pub parity_dump: bool,
        pub use_basin: bool,
        pub basin_resident: usize,
        pub basin_host_mib: usize,
        pub basin_index: i32, // -1=auto (quest<=256K, sphere>256K), 0=sphere, 1=quest
        pub basin_nvme: Option<PathBuf>,
    }

    impl Default for RunOptions {

Anchor (in RunOptions::default()):

code
Rust
download
content_copy
expand_less
prefill_batch: 512,
                parity_dump: false,
            }

Replacement:

code
Rust
download
content_copy
expand_less
prefill_batch: 512,
                parity_dump: false,
                use_basin: false,
                basin_resident: 2048,
                basin_host_mib: 12288,
                basin_index: -1,
                basin_nvme: None,
            }

Anchor (in mod engine, right after impl ZhaLayerCache and pub enum VisitKv):

code
Rust
download
content_copy
expand_less
pub enum VisitKv {
        Swa {
            k: GpuAlloc,
            v: GpuAlloc,
            ring: usize,
            fmt: KvFmt,
            k_rb: usize,
            v_rb: usize,
        },
        FullDense {
            k: GpuAlloc,
            v: GpuAlloc,
            cap: usize,
            fmt: KvFmt,
            k_rb: usize,
            v_rb: usize,
        },
        Zha(ZhaLayerCache),
    }

    impl VisitKv {
        pub fn vram_bytes(&self) -> usize {
            match self {
                Self::Swa { k, v, .. } | Self::FullDense { k, v, .. } => k.bytes + v.bytes,
                Self::Zha(z) => z.vram_bytes(),
            }
        }
        pub fn host_bytes(&self) -> usize {
            match self {
                Self::Zha(z) => z.host_bytes(),
                _ => 0,
            }
        }
        pub fn recent_kv_ptr(&self) -> (CuDevPtr, CuDevPtr, usize, i32) {
            match self {
                Self::Swa { k, v, ring, fmt, .. } => (k.ptr, v.ptr, *ring, *fmt as i32),
                Self::FullDense { k, v, .. } => (k.ptr, v.ptr, 0, match self { Self::FullDense { fmt, .. } => *fmt as i32, _ => 2 }),
                Self::Zha(z) => (z.d_recent_k.ptr, z.d_recent_v.ptr, z.recent_ring, KvFmt::Q8_0 as i32),
            }
        }
    }

Replacement:

code
Rust
download
content_copy
expand_less
pub struct BasinLayerCache {
        pub blk_size: usize,
        pub max_blocks: usize,
        pub w_blocks: usize,
        pub top_k: usize,
        pub index_mode: i32, // 0 = SphereIndex (72B/blk), 1 = Quest Shrunk-Box INT8 (260B/blk)
        pub slab_fmt: i32,   // 4 = Q4_0 (72B/vec), 3 = K8V4, 2 = Q8_0 (136B/vec)
        pub ring_fmt: i32,
        pub recent_ring: usize,
        pub host_cap_toks: usize,
        pub built_blocks: usize,
        pub h_kc: PinnedAlloc,
        pub h_ks: PinnedAlloc,
        pub h_vc: PinnedAlloc,
        pub h_vs: PinnedAlloc,
        pub nvme: Option<win::NvmeStore>,
        pub d_idx: GpuAlloc,
        pub d_slab_k: GpuAlloc,
        pub d_slab_v: GpuAlloc,
        pub d_cmap: GpuAlloc,
        pub d_owner: GpuAlloc,
        pub d_hand: GpuAlloc,
        pub d_sel_ids: GpuAlloc,
        pub d_sel_cnt: GpuAlloc,
        pub d_recent_k: GpuAlloc,
        pub d_recent_v: GpuAlloc,
    }

    impl BasinLayerCache {
        pub fn vram_bytes(&self) -> usize {
            self.d_idx.bytes + self.d_slab_k.bytes + self.d_slab_v.bytes
                + self.d_cmap.bytes + self.d_owner.bytes + self.d_hand.bytes
                + self.d_sel_ids.bytes + self.d_sel_cnt.bytes
                + self.d_recent_k.bytes + self.d_recent_v.bytes
        }
        pub fn host_bytes(&self) -> usize {
            self.h_kc.bytes + self.h_ks.bytes + self.h_vc.bytes + self.h_vs.bytes
        }
        pub fn reset(&mut self, cu: &CuContextState) -> Result<(), String> {
            let neg1 = vec![-1i32; self.d_cmap.bytes / 4];
            cu.htod(self.d_cmap.ptr, unsafe { std::slice::from_raw_parts(neg1.as_ptr() as *const u8, self.d_cmap.bytes) })?;
            let neg1_ow = vec![-1i32; self.d_owner.bytes / 4];
            cu.htod(self.d_owner.ptr, unsafe { std::slice::from_raw_parts(neg1_ow.as_ptr() as *const u8, self.d_owner.bytes) })?;
            cu.memset_zero_async(self.d_hand.ptr, self.d_hand.bytes, cu.st_main)?;
            cu.sync()?;
            self.built_blocks = 0;
            Ok(())
        }
        pub fn evict_from(&mut self, cu: &CuContextState, kernels: &CudaKernels, new_pos: usize, n_kv: usize) -> Result<(), String> {
            let new_blks = new_pos / self.blk_size;
            if new_blks >= self.built_blocks {
                return Ok(());
            }
            if new_blks == 0 {
                return self.reset(cu);
            }
            let (mut pow, mut pcm, mut nkv_i, mut w_i, mut mb_i, mut fb_i) = (
                self.d_owner.ptr, self.d_cmap.ptr,
                n_kv as i32, self.w_blocks as i32, self.max_blocks as i32, new_blks as i32,
            );
            kernels.launch(
                cu, kernels.zha_cache_evict_from, (((self.w_blocks + 255) / 256) as u32, n_kv as u32, 1),
                (256, 1, 1), 0, cu.st_main,
                &mut [cptr(&mut pow), cptr(&mut pcm), cptr(&mut nkv_i), cptr(&mut w_i), cptr(&mut mb_i), cptr(&mut fb_i)],
            )?;
            self.built_blocks = new_blks;
            Ok(())
        }
        pub fn spill_block_if_needed(&mut self, blk: usize, n_kv: usize) -> Result<(), String> {
            let host_cap_blks = self.host_cap_toks / self.blk_size;
            if blk < host_cap_blks { return Ok(()); }
            let Some(ref mut nvme) = self.nvme else { return Ok(()); };
            let slot_blk = blk % host_cap_blks;
            let t0 = slot_blk * self.blk_size;
            let n_vecs = self.blk_size * n_kv;
            let cb = n_vecs * 64;
            let sb = n_vecs * 4;
            let mut packed = Vec::with_capacity(2 * (cb + sb));
            packed.extend_from_slice(&self.h_kc.as_slice()[t0 * n_kv * 64..t0 * n_kv * 64 + cb]);
            packed.extend_from_slice(&self.h_ks.as_slice()[t0 * n_kv * 4..t0 * n_kv * 4 + sb]);
            packed.extend_from_slice(&self.h_vc.as_slice()[t0 * n_kv * 64..t0 * n_kv * 64 + cb]);
            packed.extend_from_slice(&self.h_vs.as_slice()[t0 * n_kv * 4..t0 * n_kv * 4 + sb]);
            nvme.write_block(blk - host_cap_blks, &packed)
        }
    }

    pub enum VisitKv {
        Swa {
            k: GpuAlloc,
            v: GpuAlloc,
            ring: usize,
            fmt: KvFmt,
            k_rb: usize,
            v_rb: usize,
        },
        FullDense {
            k: GpuAlloc,
            v: GpuAlloc,
            cap: usize,
            fmt: KvFmt,
            k_rb: usize,
            v_rb: usize,
        },
        Zha(ZhaLayerCache),
        Basin(BasinLayerCache),
    }

    impl VisitKv {
        pub fn vram_bytes(&self) -> usize {
            match self {
                Self::Swa { k, v, .. } | Self::FullDense { k, v, .. } => k.bytes + v.bytes,
                Self::Zha(z) => z.vram_bytes(),
                Self::Basin(b) => b.vram_bytes(),
            }
        }
        pub fn host_bytes(&self) -> usize {
            match self {
                Self::Zha(z) => z.host_bytes(),
                Self::Basin(b) => b.host_bytes(),
                _ => 0,
            }
        }
        pub fn recent_kv_ptr(&self) -> (CuDevPtr, CuDevPtr, usize, i32) {
            match self {
                Self::Swa { k, v, ring, fmt, .. } => (k.ptr, v.ptr, *ring, *fmt as i32),
                Self::FullDense { k, v, .. } => (k.ptr, v.ptr, 0, match self { Self::FullDense { fmt, .. } => *fmt as i32, _ => 2 }),
                Self::Zha(z) => (z.d_recent_k.ptr, z.d_recent_v.ptr, z.recent_ring, KvFmt::Q8_0 as i32),
                Self::Basin(b) => (b.d_recent_k.ptr, b.d_recent_v.ptr, b.recent_ring, b.ring_fmt),
            }
        }
    }

Anchor (in EngineScratch struct — add d_basin_scores):

code
Rust
download
content_copy
expand_less
pub d_zha_tail_part: Option<GpuAlloc>,
        pub d_w_f16: GpuAlloc,

Replacement:

code
Rust
download
content_copy
expand_less
pub d_zha_tail_part: Option<GpuAlloc>,
        pub d_basin_scores: Option<GpuAlloc>,
        pub d_w_f16: GpuAlloc,
Edit 2 — Allocate VisitKv::Basin in InklingEngine::new (1M Addressing: 16,384 × 64) + Checkpoint / Rollback / Status Integration

Mechanism: When --use-basin is enabled, routes all 8 full-attention visits to BasinLayerCache (max_blocks <= 16,384 = 1,048,576 tokens, static GPU slab --basin-resident, auto SphereIndex > 256K or Quest ≤ 256K, pinned WHT-INT4 host RAM within --basin-host-mib + optional --basin-nvme spill) and wires rollback eviction, checkpoints, and /v1/kv/status.

Anchor (in InklingEngine::new — allocate VisitKv::Basin branch right before else if let Some(ref zr) = zha_refs):

code
Rust
download
content_copy
expand_less
for &(il, pass) in &visits {
                let is_full = !spec.sw_pattern[il];
                if !is_full {
                    let ring = spec.swa + opts.prefill_batch.clamp(8, 512) + 16;
                    let k_rb = opts.kv_fmt.k_row_bytes(spec.n_kv, spec.head_dim);
                    let v_rb = opts.kv_fmt.v_row_bytes(spec.n_kv, spec.head_dim);
                    kvs.push(VisitKv::Swa {
                        k: GpuAlloc::zero(&cu, ring * k_rb)?,
                        v: GpuAlloc::zero(&cu, ring * v_rb)?,
                        ring,
                        fmt: opts.kv_fmt,
                        k_rb,
                        v_rb,
                    });
                } else if let Some(ref zr) = zha_refs {

Replacement:

code
Rust
download
content_copy
expand_less
let n_full_visits = visits.iter().filter(|&&(il, _)| !spec.sw_pattern[il]).count().max(1);
            let mut full_v_ord = 0usize;
            for &(il, pass) in &visits {
                let is_full = !spec.sw_pattern[il];
                if !is_full {
                    let ring = spec.swa + opts.prefill_batch.clamp(8, 512) + 16;
                    let k_rb = opts.kv_fmt.k_row_bytes(spec.n_kv, spec.head_dim);
                    let v_rb = opts.kv_fmt.v_row_bytes(spec.n_kv, spec.head_dim);
                    kvs.push(VisitKv::Swa {
                        k: GpuAlloc::zero(&cu, ring * k_rb)?,
                        v: GpuAlloc::zero(&cu, ring * v_rb)?,
                        ring,
                        fmt: opts.kv_fmt,
                        k_rb,
                        v_rb,
                    });
                } else if opts.use_basin {
                    let blk_size = 64usize;
                    let max_blocks = ((opts.max_context + blk_size - 1) / blk_size).clamp(1, 16384);
                    let w_blocks = ((opts.basin_resident + blk_size - 1) / blk_size).clamp(4, 128).min(max_blocks.max(4));
                    let top_k = (w_blocks * 3 / 4).max(4).min(w_blocks);
                    let index_mode = if opts.basin_index >= 0 { opts.basin_index } else if opts.max_context > 262_144 { 0 } else { 1 };
                    let idx_stride = if index_mode == 0 { 72usize } else { 260usize };
                    let slab_fmt = match opts.kv_fmt { KvFmt::Q4_0 => 4, KvFmt::K8V4 => 3, _ => 2 };
                    let tok_k_b = if slab_fmt == 4 { 72usize } else { 136usize };
                    let tok_v_b = if slab_fmt == 4 || slab_fmt == 3 { 72usize } else { 136usize };
                    let ring_fmt_enum = match opts.kv_fmt { KvFmt::Q4_0 => KvFmt::Q4_0, KvFmt::K8V4 => KvFmt::K8V4, _ => KvFmt::Q8_0 };
                    let recent_ring = 256 + blk_size + opts.prefill_batch.clamp(8, 512) + 16;
                    let visit_host_bytes = (opts.basin_host_mib.max(64) << 20) / n_full_visits;
                    let bytes_per_tok_host = spec.n_kv * 68 * 2;
                    let host_cap_toks = ((visit_host_bytes / bytes_per_tok_host).min(opts.max_context).max(blk_size * 4) / blk_size) * blk_size;
                    let h_kc = PinnedAlloc::new(&cu, host_cap_toks * spec.n_kv * 64)?;
                    let h_ks = PinnedAlloc::new(&cu, host_cap_toks * spec.n_kv * 4)?;
                    let h_vc = PinnedAlloc::new(&cu, host_cap_toks * spec.n_kv * 64)?;
                    let h_vs = PinnedAlloc::new(&cu, host_cap_toks * spec.n_kv * 4)?;
                    let nvme = if let Some(ref np) = opts.basin_nvme {
                        let p = PathBuf::from(format!("{}.v{}", np.display(), full_v_ord));
                        Some(win::NvmeStore::create(&p, blk_size * bytes_per_tok_host)?)
                    } else { None };
                    full_v_ord += 1;
                    let d_idx = GpuAlloc::zero(&cu, spec.n_kv * max_blocks * idx_stride)?;
                    let d_slab_k = GpuAlloc::zero(&cu, spec.n_kv * w_blocks * blk_size * tok_k_b)?;
                    let d_slab_v = GpuAlloc::zero(&cu, spec.n_kv * w_blocks * blk_size * tok_v_b)?;
                    let d_cmap = GpuAlloc::new(&cu, spec.n_kv * max_blocks * 4)?;
                    let d_owner = GpuAlloc::new(&cu, spec.n_kv * w_blocks * 4)?;
                    let d_hand = GpuAlloc::zero(&cu, spec.n_kv * 4)?;
                    let d_sel_ids = GpuAlloc::zero(&cu, spec.n_kv * w_blocks * 4)?;
                    let d_sel_cnt = GpuAlloc::zero(&cu, spec.n_kv * 4)?;
                    let d_recent_k = GpuAlloc::zero(&cu, recent_ring * ring_fmt_enum.k_row_bytes(spec.n_kv, spec.head_dim))?;
                    let d_recent_v = GpuAlloc::zero(&cu, recent_ring * ring_fmt_enum.v_row_bytes(spec.n_kv, spec.head_dim))?;
                    let mut bc = BasinLayerCache {
                        blk_size, max_blocks, w_blocks, top_k, index_mode, slab_fmt,
                        ring_fmt: ring_fmt_enum as i32, recent_ring, host_cap_toks, built_blocks: 0,
                        h_kc, h_ks, h_vc, h_vs, nvme, d_idx, d_slab_k, d_slab_v, d_cmap, d_owner, d_hand,
                        d_sel_ids, d_sel_cnt, d_recent_k, d_recent_v,
                    };
                    bc.reset(&cu)?;
                    kvs.push(VisitKv::Basin(bc));
                } else if let Some(ref zr) = zha_refs {

Anchor (in InklingEngine::new — init d_basin_scores):

code
Rust
download
content_copy
expand_less
d_zha_tail_part: if zha_enabled {
                    Some(GpuAlloc::zero(&cu, 8 * spec.n_head * (spec.head_dim + 2) * 4)?)
                } else { None },
                d_w_f16: GpuAlloc::zero(&cu, 3072 * 2304 * 2)?,

Replacement:

code
Rust
download
content_copy
expand_less
d_zha_tail_part: if zha_enabled {
                    Some(GpuAlloc::zero(&cu, 8 * spec.n_head * (spec.head_dim + 2) * 4)?)
                } else { None },
                d_basin_scores: if opts.use_basin {
                    let mb = ((opts.max_context + 63) / 64).clamp(1, 16384);
                    Some(GpuAlloc::zero(&cu, spec.n_kv * mb * 4)?)
                } else { None },
                d_w_f16: GpuAlloc::zero(&cu, 3072 * 2304 * 2)?,

Anchor (in InklingEngine::reset, capture_checkpoint, restore_checkpoint, rewind_speculative — handle VisitKv::Basin):

code
Rust
download
content_copy
expand_less
for kv in &mut self.kvs {
                if let VisitKv::Zha(z) = kv {
                    z.reset(&self.cu)?;
                }
            }

Replacement:

code
Rust
download
content_copy
expand_less
for kv in &mut self.kvs {
                match kv {
                    VisitKv::Zha(z) => z.reset(&self.cu)?,
                    VisitKv::Basin(b) => b.reset(&self.cu)?,
                    _ => {}
                }
            }

Anchor (in capture_checkpoint — save Basin recent-256 ring):

code
Rust
download
content_copy
expand_less
VisitKv::FullDense { .. } => {}
                }
            }

Replacement:

code
Rust
download
content_copy
expand_less
VisitKv::Basin(b) => {
                        let lo = (pos.saturating_sub(256) / b.blk_size) * b.blk_size;
                        let cnt = pos - lo;
                        let bk_rb = if b.ring_fmt == 4 { KvFmt::Q4_0.k_row_bytes(self.spec.n_kv, self.spec.head_dim) } else { zk_rb };
                        let bv_rb = if b.ring_fmt == 4 || b.ring_fmt == 3 { KvFmt::Q4_0.v_row_bytes(self.spec.n_kv, self.spec.head_dim) } else { zv_rb };
                        let mut ks = vec![0u8; cnt * bk_rb];
                        let mut vs = vec![0u8; cnt * bv_rb];
                        if cnt > 0 {
                            let s0 = lo % b.recent_ring;
                            let n1 = cnt.min(b.recent_ring - s0);
                            let n2 = cnt - n1;
                            self.cu.dtoh_async(&mut ks[..n1 * bk_rb], b.d_recent_k.ptr + (s0 * bk_rb) as u64, self.cu.st_main)?;
                            self.cu.dtoh_async(&mut vs[..n1 * bv_rb], b.d_recent_v.ptr + (s0 * bv_rb) as u64, self.cu.st_main)?;
                            if n2 > 0 {
                                self.cu.dtoh_async(&mut ks[n1 * bk_rb..], b.d_recent_k.ptr, self.cu.st_main)?;
                                self.cu.dtoh_async(&mut vs[n1 * bv_rb..], b.d_recent_v.ptr, self.cu.st_main)?;
                            }
                        }
                        zha_rec_k.push(ks);
                        zha_rec_v.push(vs);
                    }
                    VisitKv::FullDense { .. } => {}
                }
            }

Anchor (in restore_checkpoint — evict Basin blocks >= pos/64 & restore recent ring):

code
Rust
download
content_copy
expand_less
VisitKv::FullDense { .. } => {}
                }
            }

Replacement:

code
Rust
download
content_copy
expand_less
VisitKv::Basin(b) => {
                        b.evict_from(&self.cu, &self.kernels, pos, self.spec.n_kv)?;
                        if zi < ckpt.zha_rec_k.len() {
                            let lo = (pos.saturating_sub(256) / b.blk_size) * b.blk_size;
                            let cnt = pos - lo;
                            let bk_rb = if b.ring_fmt == 4 { KvFmt::Q4_0.k_row_bytes(self.spec.n_kv, self.spec.head_dim) } else { zk_rb };
                            let bv_rb = if b.ring_fmt == 4 || b.ring_fmt == 3 { KvFmt::Q4_0.v_row_bytes(self.spec.n_kv, self.spec.head_dim) } else { zv_rb };
                            let (ks, vs) = (&ckpt.zha_rec_k[zi], &ckpt.zha_rec_v[zi]);
                            if cnt > 0 && ks.len() == cnt * bk_rb {
                                let s0 = lo % b.recent_ring;
                                let n1 = cnt.min(b.recent_ring - s0);
                                let n2 = cnt - n1;
                                self.cu.htod_async(b.d_recent_k.ptr + (s0 * bk_rb) as u64, &ks[..n1 * bk_rb], self.cu.st_main)?;
                                self.cu.htod_async(b.d_recent_v.ptr + (s0 * bv_rb) as u64, &vs[..n1 * bv_rb], self.cu.st_main)?;
                                if n2 > 0 {
                                    self.cu.htod_async(b.d_recent_k.ptr, &ks[n1 * bk_rb..], self.cu.st_main)?;
                                    self.cu.htod_async(b.d_recent_v.ptr, &vs[n1 * bv_rb..], self.cu.st_main)?;
                                }
                            }
                        }
                        zi += 1;
                    }
                    VisitKv::FullDense { .. } => {}
                }
            }

Anchor (in rewind_speculative):

code
Rust
download
content_copy
expand_less
for kv in &mut self.kvs {
                if let VisitKv::Zha(z) = kv {
                    z.evict_from(&self.cu, &self.kernels, new_pos, self.spec.n_kv)?;
                }
            }

Replacement:

code
Rust
download
content_copy
expand_less
for kv in &mut self.kvs {
                match kv {
                    VisitKv::Zha(z) => z.evict_from(&self.cu, &self.kernels, new_pos, self.spec.n_kv)?,
                    VisitKv::Basin(b) => b.evict_from(&self.cu, &self.kernels, new_pos, self.spec.n_kv)?,
                    _ => {}
                }
            }
Edit 3 — eval_rows BasinKV Full-Attention Dispatch (Store WHT-INT4 + Build Quest/Sphere Index + Score/Select + Async st_swap Promotion + Static Slab Attention)

Mechanism: Routes VisitKv::Basin visits through the 6 BasinKV megakernels: offloads every token as randomized WHT-INT4 to pinned host RAM (spilling to NVMe beyond --basin-host-mib), builds Quest/Sphere block indices as 64-token blocks seal, scores up to 16,384 blocks (1M tokens) on GPU, promotes missed blocks + 1-hop b+1 successors asynchronously on st_swap via PCIe UVA, and attends over the fixed-size GPU slab + recent 256-token ring.

Anchor (in eval_rows, right after // 4) Attention (SWA / FullDense / ZHA)):

code
Rust
download
content_copy
expand_less
// 4) Attention (SWA / FullDense / ZHA)
                let mut zha_built_needed = false;
                if let VisitKv::Zha(ref mut z) = self.kvs[v_idx] {

Replacement:

code
Rust
download
content_copy
expand_less
// 4) Attention (SWA / FullDense / ZHA / BasinKV)
                let mut zha_built_needed = false;
                if let VisitKv::Basin(ref mut b) = self.kvs[v_idx] {
                    // 1) Store [pos0..pos0+rows) into pinned host WHT-INT4 (and spill old blocks to NVMe if wrapped)
                    if b.nvme.is_some() {
                        let first_blk = pos0 / b.blk_size;
                        let last_blk = (pos0 + rows - 1) / b.blk_size;
                        for blk in first_blk..=last_blk {
                            b.spill_block_if_needed(blk, n_kv)?;
                        }
                    }
                    {
                        let total_w = rows * n_kv;
                        let (mut pk, mut pv, mut phkc, mut phks, mut phvc, mut phvs) =
                            (self.scratch.d_k.ptr, self.scratch.d_v.ptr, b.h_kc.dev, b.h_ks.dev, b.h_vc.dev, b.h_vs.dev);
                        let (mut nkv_i, mut p0_i, mut nr_i, mut hcap_i) = (n_kv as i32, pos0 as i64, rows as i32, b.host_cap_toks as i64);
                        self.kernels.launch(
                            &self.cu, self.kernels.basin_store_wht4, (((total_w + 3) / 4) as u32, 1, 1),
                            (128, 1, 1), 0, self.cu.st_main,
                            &mut [cptr(&mut pk), cptr(&mut pv), cptr(&mut phkc), cptr(&mut phks), cptr(&mut phvc), cptr(&mut phvs), cptr(&mut nkv_i), cptr(&mut p0_i), cptr(&mut nr_i), cptr(&mut hcap_i)],
                        )?;
                    }
                    // 2) Build Quest/Sphere GPU index for newly sealed 64-token blocks
                    let target_blks = ((pos0 + rows) / b.blk_size).min(b.max_blocks);
                    if target_blks > b.built_blocks {
                        let new_b = target_blks - b.built_blocks;
                        let (mut phkc, mut phks, mut pidx) = (b.h_kc.dev, b.h_ks.dev, b.d_idx.ptr);
                        let (mut nkv_i, mut bsz_i, mut b0_i, mut nb_i, mut mb_i, mut im_i) =
                            (n_kv as i32, b.blk_size as i32, b.built_blocks as i32, new_b as i32, b.max_blocks as i32, b.index_mode);
                        self.kernels.launch(
                            &self.cu, self.kernels.basin_build_index, (new_b as u32, n_kv as u32, 1),
                            (32, 1, 1), 0, self.cu.st_main,
                            &mut [cptr(&mut phkc), cptr(&mut phks), cptr(&mut pidx), cptr(&mut nkv_i), cptr(&mut bsz_i), cptr(&mut b0_i), cptr(&mut nb_i), cptr(&mut mb_i), cptr(&mut im_i)],
                        )?;
                        b.built_blocks = target_blks;
                    }
                    // 3) Score + Top-K (+ b+1 co-fetch) + Async st_swap PCIe Promote + Fixed-Slab Attention
                    let p_bsc = self.scratch.d_basin_scores.as_ref().unwrap().ptr;
                    let mut t0 = 0usize;
                    while t0 < rows {
                        let chunk_r = (rows - t0).min(8);
                        let p_start = pos0 + t0;
                        let n_blks_far = (p_start.saturating_sub(256) / b.blk_size).min(b.built_blocks);
                        let q_b = self.scratch.d_q.ptr + (t0 * n_head * dim * 4) as u64;
                        let r_b = self.scratch.d_rel.ptr + (t0 * n_head * n_rel * 4) as u64;
                        let sk_b = self.scratch.d_sink.ptr + (t0 * n_head * 4) as u64;
                        let o_b = self.scratch.d_attn_o.ptr + (t0 * n_head * dim * 4) as u64;
                        if n_blks_far == 0 {
                            let (mut pq, mut pr, mut psk, mut prb, mut pkc, mut pvc, mut po) =
                                (q_b, r_b, sk_b, lw.attn_rel_bias.gpu.ptr, b.d_recent_k.ptr, b.d_recent_v.ptr, o_b);
                            let (mut nh_i, mut nkv_i, mut dim_i, mut nr_i, mut ext_i, mut win_i, mut ri, mut fmt_i, mut qs_f, mut p0_i, mut nrw_i) =
                                (n_head as i32, n_kv as i32, dim as i32, n_rel as i32, extent as i32, 0i32, b.recent_ring as i32, b.ring_fmt, qscale, p_start as i64, chunk_r as i32);
                            self.kernels.launch(
                                &self.cu, self.kernels.ink_flash_exact, (n_head as u32, chunk_r as u32, 1), (128, 1, 1), 0, self.cu.st_main,
                                &mut [cptr(&mut pq), cptr(&mut pr), cptr(&mut psk), cptr(&mut prb), cptr(&mut pkc), cptr(&mut pvc), cptr(&mut po), cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut dim_i), cptr(&mut nr_i), cptr(&mut ext_i), cptr(&mut win_i), cptr(&mut ri), cptr(&mut fmt_i), cptr(&mut qs_f), cptr(&mut p0_i), cptr(&mut nrw_i)],
                            )?;
                        } else {
                            let (mut pq, mut pidx, mut pcm) = (q_b, b.d_idx.ptr, b.d_cmap.ptr);
                            let (mut nh_i, mut nkv_i, mut nr_i, mut nb_i, mut mb_i, mut im_i, mut qs_f, mut al_f, mut st_f, mut psc_o) =
                                (n_head as i32, n_kv as i32, chunk_r as i32, n_blks_far as i32, b.max_blocks as i32, b.index_mode, qscale, 0.25f32, 1.0f32, p_bsc);
                            self.kernels.launch(
                                &self.cu, self.kernels.basin_score_blocks, (((n_blks_far + 7) / 8) as u32, n_kv as u32, 1), (256, 1, 1), 0, self.cu.st_main,
                                &mut [cptr(&mut pq), cptr(&mut pidx), cptr(&mut pcm), cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut nr_i), cptr(&mut nb_i), cptr(&mut mb_i), cptr(&mut im_i), cptr(&mut qs_f), cptr(&mut al_f), cptr(&mut st_f), cptr(&mut psc_o)],
                            )?;
                            let (mut psc_i, mut nkv_2, mut nb_2, mut mb_2, mut tk_i, mut wb_i, mut psi_o, mut pscnt_o) =
                                (p_bsc, n_kv as i32, n_blks_far as i32, b.max_blocks as i32, b.top_k as i32, b.w_blocks as i32, b.d_sel_ids.ptr, b.d_sel_cnt.ptr);
                            self.kernels.launch(
                                &self.cu, self.kernels.basin_select_topk, (n_kv as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main,
                                &mut [cptr(&mut psc_i), cptr(&mut nkv_2), cptr(&mut nb_2), cptr(&mut mb_2), cptr(&mut tk_i), cptr(&mut wb_i), cptr(&mut psi_o), cptr(&mut pscnt_o)],
                            )?;
                            // Async PCIe UVA block promotion on st_swap, fenced cleanly with ev_swap
                            unsafe {
                                self.cu.api.ck((self.cu.api.cu_event_record)(self.cu.ev_swap, self.cu.st_main), "ev_bs1")?;
                                self.cu.api.ck((self.cu.api.cu_stream_wait_event)(self.cu.st_swap, self.cu.ev_swap, 0), "ev_bsw1")?;
                            }
                            let (mut phkc, mut phks, mut phvc, mut phvs, mut pcm2, mut pow, mut phn, mut psi2, mut psc2, mut psk, mut psv) =
                                (b.h_kc.dev, b.h_ks.dev, b.h_vc.dev, b.h_vs.dev, b.d_cmap.ptr, b.d_owner.ptr, b.d_hand.ptr, b.d_sel_ids.ptr, b.d_sel_cnt.ptr, b.d_slab_k.ptr, b.d_slab_v.ptr);
                            let (mut nkv_p, mut bsz_p, mut wb_p, mut mb_p, mut sf_p) = (n_kv as i32, b.blk_size as i32, b.w_blocks as i32, b.max_blocks as i32, b.slab_fmt);
                            self.kernels.launch(
                                &self.cu, self.kernels.basin_promote_wht4, (n_kv as u32, 1, 1), (128, 1, 1), 0, self.cu.st_swap,
                                &mut [cptr(&mut phkc), cptr(&mut phks), cptr(&mut phvc), cptr(&mut phvs), cptr(&mut pcm2), cptr(&mut pow), cptr(&mut phn), cptr(&mut psi2), cptr(&mut psc2), cptr(&mut psk), cptr(&mut psv), cptr(&mut nkv_p), cptr(&mut bsz_p), cptr(&mut wb_p), cptr(&mut mb_p), cptr(&mut sf_p)],
                            )?;
                            unsafe {
                                self.cu.api.ck((self.cu.api.cu_event_record)(self.cu.ev_swap, self.cu.st_swap), "ev_bs2")?;
                                let _ = (self.cu.api.cu_stream_query)(self.cu.st_swap);
                                self.cu.api.ck((self.cu.api.cu_stream_wait_event)(self.cu.st_main, self.cu.ev_swap, 0), "ev_bsw2")?;
                            }
                            let (mut pq3, mut pr3, mut psk3, mut prb3, mut pslk, mut pslv, mut sf3) =
                                (q_b, r_b, sk_b, lw.attn_rel_bias.gpu.ptr, b.d_slab_k.ptr, b.d_slab_v.ptr, b.slab_fmt);
                            let (mut prk3, mut prv3, mut ring_3, mut rfmt_3, mut pcm3, mut psi3, mut psc3, mut po3) =
                                (b.d_recent_k.ptr, b.d_recent_v.ptr, b.recent_ring as i32, b.ring_fmt, b.d_cmap.ptr, b.d_sel_ids.ptr, b.d_sel_cnt.ptr, o_b);
                            let (mut nh_3, mut nkv_3, mut hd_3, mut nr_3, mut ext_3, mut bsz_3, mut wb_3, mut nb_3, mut mb_3, mut qs_3, mut pos_3, mut rows_3) =
                                (n_head as i32, n_kv as i32, dim as i32, n_rel as i32, extent as i32, b.blk_size as i32, b.w_blocks as i32, n_blks_far as i32, b.max_blocks as i32, qscale, p_start as i64, chunk_r as i32);
                            self.kernels.launch(
                                &self.cu, self.kernels.basin_attend_slab, (n_head as u32, chunk_r as u32, 1), (128, 1, 1), 0, self.cu.st_main,
                                &mut [
                                    cptr(&mut pq3), cptr(&mut pr3), cptr(&mut psk3), cptr(&mut prb3), cptr(&mut pslk), cptr(&mut pslv), cptr(&mut sf3),
                                    cptr(&mut prk3), cptr(&mut prv3), cptr(&mut ring_3), cptr(&mut rfmt_3), cptr(&mut pcm3), cptr(&mut psi3), cptr(&mut psc3), cptr(&mut po3),
                                    cptr(&mut nh_3), cptr(&mut nkv_3), cptr(&mut hd_3), cptr(&mut nr_3), cptr(&mut ext_3), cptr(&mut bsz_3), cptr(&mut wb_3), cptr(&mut nb_3), cptr(&mut mb_3), cptr(&mut qs_3), cptr(&mut pos_3), cptr(&mut rows_3),
                                ],
                            )?;
                        }
                        t0 += chunk_r;
                    }
                } else if let VisitKv::Zha(ref mut z) = self.kvs[v_idx] {
Edit 4 — CLI Flags (--use-basin, --basin-resident, --basin-host-mib, --basin-index, --basin-nvme) + /v1/kv/status + BasinKV --self-test-cuda Case

Mechanism: Exposes all 5 BasinKV flags cleanly in CLI/help, reports BasinKV state in /v1/kv/status, and adds an end-to-end BasinKV test (store_wht4 → build_index (Sphere + Quest) → score_blocks → select_topk → promote_wht4 → attend_slab) to --self-test-cuda.

Anchor (in server::print_usage):

code
Rust
download
content_copy
expand_less
\x20 --zha-max-sel <N>           ZHA selected top chunks per step (default 16)\n\

Replacement:

code
Rust
download
content_copy
expand_less
\x20 --zha-max-sel <N>           ZHA selected top chunks per step (default 16)\n\
             \x20 --use-basin                 Enable BasinKV 1M-context host/NVMe KV offload (WHT-INT4 + Quest/Sphere)\n\
             \x20 --basin-resident <N>        Fixed GPU resident KV tokens per full-attn head (default 2048)\n\
             \x20 --basin-host-mib <N>        Pinned host RAM budget MiB for BasinKV WHT-INT4 (default 12288)\n\
             \x20 --basin-index <quest|sphere> BasinKV GPU block index mode (default auto: quest<=256K, sphere>256K)\n\
             \x20 --basin-nvme <PATH>         Optional NVMe spill file prefix for blocks past --basin-host-mib\n\

Anchor (in server::parse_cli):

code
Rust
download
content_copy
expand_less
"--zha-max-sel" => cfg.run_opts.zha_max_sel = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --zha-max-sel")?,

Replacement:

code
Rust
download
content_copy
expand_less
"--zha-max-sel" => cfg.run_opts.zha_max_sel = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --zha-max-sel")?,
                "--use-basin" | "--basinkv" => cfg.run_opts.use_basin = true,
                "--basin-resident" => cfg.run_opts.basin_resident = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --basin-resident")?,
                "--basin-host-mib" => cfg.run_opts.basin_host_mib = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --basin-host-mib")?,
                "--basin-index" => {
                    let v = next_val(args, &mut i, a)?;
                    cfg.run_opts.basin_index = match v.trim().to_ascii_lowercase().as_str() {
                        "sphere" => 0,
                        "quest" => 1,
                        "auto" => -1,
                        _ => return Err(format!("Bad --basin-index '{}' (expected quest|sphere|auto)", v)),
                    };
                }
                "--basin-nvme" => cfg.run_opts.basin_nvme = Some(PathBuf::from(next_val(args, &mut i, a)?)),

Anchor (in server::build_kv_status_json — expose basin_enabled & basin_blocks_built):

code
Rust
download
content_copy
expand_less
("zha_chunks_built".to_string(), json::Val::Num(zha_chunks_built as f64)),

Replacement:

code
Rust
download
content_copy
expand_less
("zha_chunks_built".to_string(), json::Val::Num(zha_chunks_built as f64)),
            ("basin_enabled".to_string(), json::Val::Bool(eng.opts.use_basin)),
            ("basin_blocks_built".to_string(), json::Val::Num(eng.kvs.iter().filter_map(|kv| match kv { engine::VisitKv::Basin(b) => Some(b.built_blocks), _ => None }).max().unwrap_or(0) as f64)),

Anchor (at end of self_test_cuda, right before println!("=== ALL CUDA SELF-TESTS PASSED ==="); — add full BasinKV WHT-INT4 + Quest/Sphere + Q8_0/Q4_0 slab parity test):

code
Rust
download
content_copy
expand_less
println!("=== ALL CUDA SELF-TESTS PASSED ===");

Replacement:

code
Rust
download
content_copy
expand_less
// ---------------------------------------------------------------------------------
    // 6. Test BasinKV 1M kernels (store_wht4 -> build_index [Sphere & Quest] -> score -> select -> promote -> attend_slab)
    // ---------------------------------------------------------------------------------
    {
        let (n_head, n_kv, hd, n_rel, extent, bsz, w_blks, max_blks, n_tok) = (24usize, 8usize, 128usize, 16usize, 1024usize, 64usize, 4usize, 8usize, 140usize);
        let n_blks = n_tok / bsz; // 2 sealed blocks (128 tok) + 12 recent tail
        let ring = 128usize;
        let qsc = 1.0f32 / (hd as f32).sqrt();
        let (hkc_h, hkc_d) = cu.alloc_pinned(256 * n_kv * 64)?;
        let (hks_h, hks_d) = cu.alloc_pinned(256 * n_kv * 4)?;
        let (hvc_h, hvc_d) = cu.alloc_pinned(256 * n_kv * 64)?;
        let (hvs_h, hvs_d) = cu.alloc_pinned(256 * n_kv * 4)?;
        let k_all: Vec<f32> = (0..n_tok * n_kv * hd).map(|i| ((i as f32 * 0.037).sin()) * 0.6).collect();
        let v_all: Vec<f32> = (0..n_tok * n_kv * hd).map(|i| ((i as f32 * 0.051).cos()) * 0.6).collect();
        let q_dec: Vec<f32> = (0..n_head * hd).map(|i| ((i as f32 * 0.067).sin()) * 0.5).collect();
        let r_dec: Vec<f32> = (0..n_head * n_rel).map(|i| ((i as f32 * 0.089).cos()) * 0.3).collect();
        let sink_d: Vec<f32> = vec![0.1f32; n_head];
        let rb_d: Vec<f32> = (0..extent * n_rel).map(|i| ((i as f32 * 0.023).sin()) * 0.2).collect();
        let d_k = DevBuf::alloc(&cu, k_all.len() * 4)?; d_k.upload_f32(&k_all)?;
        let d_v = DevBuf::alloc(&cu, v_all.len() * 4)?; d_v.upload_f32(&v_all)?;
        let d_q = DevBuf::alloc(&cu, q_dec.len() * 4)?; d_q.upload_f32(&q_dec)?;
        let d_r = DevBuf::alloc(&cu, r_dec.len() * 4)?; d_r.upload_f32(&r_dec)?;
        let d_sk = DevBuf::alloc(&cu, sink_d.len() * 4)?; d_sk.upload_f32(&sink_d)?;
        let d_rb = DevBuf::alloc(&cu, rb_d.len() * 4)?; d_rb.upload_f32(&rb_d)?;
        let d_out = DevBuf::alloc(&cu, q_dec.len() * 4)?;
        let kv_q8_rb = n_kv * hd + n_kv * (hd / 32) * 2;
        let d_rk = DevBuf::zero(&cu, ring * kv_q8_rb)?;
        let d_rv = DevBuf::zero(&cu, ring * kv_q8_rb)?;
        // Store 12 tail tokens [128..140) into Q8_0 recent ring (identity conv)
        let dks0 = DevBuf::zero(&cu, 3 * n_kv * hd * 4)?;
        let dvs0 = DevBuf::zero(&cu, 3 * n_kv * hd * 4)?;
        let dkw0 = DevBuf::zero(&cu, n_kv * hd * 4 * 4)?;
        let dvw0 = DevBuf::zero(&cu, n_kv * hd * 4 * 4)?;
        let dkt = DevBuf::alloc(&cu, 12 * n_kv * hd * 4)?;
        let dvt = DevBuf::alloc(&cu, 12 * n_kv * hd * 4)?;
        {
            let (mut pq, mut pr, mut pqs, mut prs, mut pkr, mut pvr, mut pk, mut pv) =
                (d_q.ptr, d_r.ptr, 0u64, 0u64, d_k.ptr + (128 * n_kv * hd * 4) as u64, d_v.ptr + (128 * n_kv * hd * 4) as u64, dkt.ptr, dvt.ptr);
            let (mut pks, mut pvs, mut pksp, mut pvsp, mut pkw, mut pvw, mut pkd, mut pvd) = (dks0.ptr, dvs0.ptr, 0u64, 0u64, dkw0.ptr, dvw0.ptr, 0u64, 0u64);
            let (mut pkc, mut pvc, mut nh_i, mut nkv_i, mut dim_i, mut nr_i, mut tp_i) = (d_rk.ptr, d_rv.ptr, n_head as i32, n_kv as i32, hd as i32, n_rel as i32, 4i32);
            let (mut qt, mut rt, mut al, mut fl, mut ep, mut kn, mut vn) = (100.0f32, 100.0f32, 0.0f32, 1.0f32, 1e-6f32, 1.0f32, 1.0f32);
            let (mut pos0_i, mut rows_i, mut ring_i, mut fmt_i) = (128i64, 12i32, ring as i32, 2i32);
            k.launch(&cu, k.ink_qkv_win, ((2 * 12 * n_head + 2 * n_kv) as u32, 1, 1), (128, 1, 1), 0, cu.st_main, &mut [
                cptr(&mut pq), cptr(&mut pr), cptr(&mut pqs), cptr(&mut prs), cptr(&mut pkr), cptr(&mut pvr), cptr(&mut pk), cptr(&mut pv),
                cptr(&mut pks), cptr(&mut pvs), cptr(&mut pksp), cptr(&mut pvsp), cptr(&mut pkw), cptr(&mut pvw), cptr(&mut pkd), cptr(&mut pvd),
                cptr(&mut pkc), cptr(&mut pvc), cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut dim_i), cptr(&mut nr_i),
                cptr(&mut tp_i), cptr(&mut qt), cptr(&mut rt), cptr(&mut al), cptr(&mut fl), cptr(&mut ep),
                cptr(&mut kn), cptr(&mut vn), cptr(&mut pos0_i), cptr(&mut rows_i), cptr(&mut ring_i), cptr(&mut fmt_i),
            ])?;
        }
        {
            let (mut pk, mut pv, mut phkc, mut phks, mut phvc, mut phvs) = (d_k.ptr, d_v.ptr, hkc_d, hks_d, hvc_d, hvs_d);
            let (mut nkv_i, mut p0_i, mut nr_i, mut hcap_i) = (n_kv as i32, 0i64, n_tok as i32, 256i64);
            k.launch(&cu, k.basin_store_wht4, (((n_tok * n_kv + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, cu.st_main, &mut [cptr(&mut pk), cptr(&mut pv), cptr(&mut phkc), cptr(&mut phks), cptr(&mut phvc), cptr(&mut phvs), cptr(&mut nkv_i), cptr(&mut p0_i), cptr(&mut nr_i), cptr(&mut hcap_i)])?;
        }
        cu.sync()?;
        let kt_g = dkt.download_f32(12 * n_kv * hd)?;
        let vt_g = dvt.download_f32(12 * n_kv * hd)?;
        let q_g = d_q.download_f32(q_dec.len())?;
        let r_g = d_r.download_f32(r_dec.len())?;

        // Exact FP32 CPU reference over all 140 tokens (blocks 0..2 exact k_all/v_all + tail 128..140 kt_g/vt_g)
        let mut cpu_ref = vec![0.0f32; n_head * hd];
        for h in 0..n_head {
            let gidx = h / (n_head / n_kv);
            let qp = &q_g[h * hd..(h + 1) * hd];
            let rp = &r_g[h * n_rel..(h + 1) * n_rel];
            let (mut m, mut l, mut o) = (0.0f32, 1.0f32, vec![0.0f32; hd]);
            for kp in 0..140usize {
                let (kv, vv) = if kp < 128 {
                    (&k_all[(kp * n_kv + gidx) * hd..(kp * n_kv + gidx + 1) * hd], &v_all[(kp * n_kv + gidx) * hd..(kp * n_kv + gidx + 1) * hd])
                } else {
                    let t = kp - 128;
                    (&kt_g[(t * n_kv + gidx) * hd..(t * n_kv + gidx + 1) * hd], &vt_g[(t * n_kv + gidx) * hd..(t * n_kv + gidx + 1) * hd])
                };
                let mut dot = 0.0f32;
                for d in 0..hd { dot += (qp[d] * qsc) * kv[d]; }
                let dist = 139 - kp;
                for d in 0..n_rel { dot += rb_d[dist * n_rel + d] * rp[d]; }
                let sc = dot - sink_d[h];
                let mn = m.max(sc);
                let (corr, pw) = ((m - mn).exp(), (sc - mn).exp());
                l = l * corr + pw;
                for d in 0..hd { o[d] = o[d] * corr + pw * vv[d]; }
                m = mn;
            }
            for d in 0..hd { cpu_ref[h * hd + d] = o[d] / l; }
        }

        for (imode, iname, sfmt, sname, tol) in [(0i32, "Sphere", 2i32, "Q8_0", 0.08f32), (1i32, "Quest", 4i32, "Q4_0", 0.12f32)] {
            let d_idx = DevBuf::zero(&cu, n_kv * max_blks * (if imode == 0 { 72 } else { 260 }))?;
            let d_sc = DevBuf::zero(&cu, n_kv * max_blks * 4)?;
            let d_sk_sl = DevBuf::zero(&cu, n_kv * w_blks * bsz * (if sfmt == 4 { 72 } else { 136 }))?;
            let d_sv_sl = DevBuf::zero(&cu, n_kv * w_blks * bsz * (if sfmt == 4 { 72 } else { 136 }))?;
            let neg1 = vec![-1i32; n_kv * max_blks];
            let d_cm = DevBuf::alloc(&cu, n_kv * max_blks * 4)?;
            d_cm.upload_bytes(unsafe { std::slice::from_raw_parts(neg1.as_ptr() as *const u8, n_kv * max_blks * 4) })?;
            let d_ow = DevBuf::alloc(&cu, n_kv * w_blks * 4)?;
            d_ow.upload_bytes(unsafe { std::slice::from_raw_parts(neg1.as_ptr() as *const u8, n_kv * w_blks * 4) })?;
            let d_hn = DevBuf::zero(&cu, n_kv * 4)?;
            let d_si = DevBuf::zero(&cu, n_kv * w_blks * 4)?;
            let d_sn = DevBuf::zero(&cu, n_kv * 4)?;
            {
                let (mut phkc, mut phks, mut pidx, mut nkv_i, mut bs_i, mut b0_i, mut nb_i, mut mb_i, mut im_i) =
                    (hkc_d, hks_d, d_idx.ptr, n_kv as i32, bsz as i32, 0i32, n_blks as i32, max_blks as i32, imode);
                k.launch(&cu, k.basin_build_index, (n_blks as u32, n_kv as u32, 1), (32, 1, 1), 0, cu.st_main, &mut [cptr(&mut phkc), cptr(&mut phks), cptr(&mut pidx), cptr(&mut nkv_i), cptr(&mut bs_i), cptr(&mut b0_i), cptr(&mut nb_i), cptr(&mut mb_i), cptr(&mut im_i)])?;
            }
            {
                let (mut pq, mut pidx, mut pcm, mut nh_i, mut nkv_i, mut nr_i, mut nb_i, mut mb_i, mut im_i, mut qs_f, mut al_f, mut st_f, mut psc_o) =
                    (d_q.ptr, d_idx.ptr, d_cm.ptr, n_head as i32, n_kv as i32, 1i32, n_blks as i32, max_blks as i32, imode, qsc, 0.25f32, 1.0f32, d_sc.ptr);
                k.launch(&cu, k.basin_score_blocks, (1, n_kv as u32, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut pq), cptr(&mut pidx), cptr(&mut pcm), cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut nr_i), cptr(&mut nb_i), cptr(&mut mb_i), cptr(&mut im_i), cptr(&mut qs_f), cptr(&mut al_f), cptr(&mut st_f), cptr(&mut psc_o)])?;
                let (mut psc_i, mut nkv_2, mut nb_2, mut mb_2, mut tk_i, mut wb_i, mut psi_o, mut pscnt_o) =
                    (d_sc.ptr, n_kv as i32, n_blks as i32, max_blks as i32, 2i32, w_blks as i32, d_si.ptr, d_sn.ptr);
                k.launch(&cu, k.basin_select_topk, (n_kv as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut psc_i), cptr(&mut nkv_2), cptr(&mut nb_2), cptr(&mut mb_2), cptr(&mut tk_i), cptr(&mut wb_i), cptr(&mut psi_o), cptr(&mut pscnt_o)])?;
            }
            {
                let (mut phkc, mut phks, mut phvc, mut phvs, mut pcm, mut pow, mut phn, mut psi, mut psc, mut psk, mut psv) =
                    (hkc_d, hks_d, hvc_d, hvs_d, d_cm.ptr, d_ow.ptr, d_hn.ptr, d_si.ptr, d_sn.ptr, d_sk_sl.ptr, d_sv_sl.ptr);
                let (mut nkv_p, mut bsz_p, mut wb_p, mut mb_p, mut sf_p) = (n_kv as i32, bsz as i32, w_blks as i32, max_blks as i32, sfmt);
                k.launch(&cu, k.basin_promote_wht4, (n_kv as u32, 1, 1), (128, 1, 1), 0, cu.st_main, &mut [cptr(&mut phkc), cptr(&mut phks), cptr(&mut phvc), cptr(&mut phvs), cptr(&mut pcm), cptr(&mut pow), cptr(&mut phn), cptr(&mut psi), cptr(&mut psc), cptr(&mut psk), cptr(&mut psv), cptr(&mut nkv_p), cptr(&mut bsz_p), cptr(&mut wb_p), cptr(&mut mb_p), cptr(&mut sf_p)])?;
            }
            {
                let (mut pq3, mut pr3, mut psk3, mut prb3, mut pslk, mut pslv, mut sf3) = (d_q.ptr, d_r.ptr, d_sk.ptr, d_rb.ptr, d_sk_sl.ptr, d_sv_sl.ptr, sfmt);
                let (mut prk3, mut prv3, mut ring_3, mut rfmt_3, mut pcm3, mut psi3, mut psc3, mut po3) = (d_rk.ptr, d_rv.ptr, ring as i32, 2i32, d_cm.ptr, d_si.ptr, d_sn.ptr, d_out.ptr);
                let (mut nh_3, mut nkv_3, mut hd_3, mut nr_3, mut ext_3, mut bsz_3, mut wb_3, mut nb_3, mut mb_3, mut qs_3, mut pos_3, mut rows_3) =
                    (n_head as i32, n_kv as i32, hd as i32, n_rel as i32, extent as i32, bsz as i32, w_blks as i32, n_blks as i32, max_blks as i32, qsc, 139i64, 1i32);
                k.launch(&cu, k.basin_attend_slab, (n_head as u32, 1, 1), (128, 1, 1), 0, cu.st_main, &mut [
                    cptr(&mut pq3), cptr(&mut pr3), cptr(&mut psk3), cptr(&mut prb3), cptr(&mut pslk), cptr(&mut pslv), cptr(&mut sf3),
                    cptr(&mut prk3), cptr(&mut prv3), cptr(&mut ring_3), cptr(&mut rfmt_3), cptr(&mut pcm3), cptr(&mut psi3), cptr(&mut psc3), cptr(&mut po3),
                    cptr(&mut nh_3), cptr(&mut nkv_3), cptr(&mut hd_3), cptr(&mut nr_3), cptr(&mut ext_3), cptr(&mut bsz_3), cptr(&mut wb_3), cptr(&mut nb_3), cptr(&mut mb_3), cptr(&mut qs_3), cptr(&mut pos_3), cptr(&mut rows_3),
                ])?;
            }
            cu.sync()?;
            let got = d_out.download_f32(q_dec.len())?;
            let mut berr = 0.0f32;
            for i in 0..got.len() { berr = berr.max((got[i] - cpu_ref[i]).abs()); }
            println!("CUDA BasinKV WHT-INT4 ({} + {} slab): max_err={:.5}", iname, sname, berr);
            if berr > tol { return Err(format!("BasinKV ({}/{}) mismatch {} > {}", iname, sname, berr, tol)); }
        }
        cu.free_pinned(hkc_h); cu.free_pinned(hks_h); cu.free_pinned(hvc_h); cu.free_pinned(hvs_h);
    }

    println!("=== ALL CUDA SELF-TESTS PASSED ===");
Long-Context CLI Benchmark Ladder (32K → 128K → 250K → 500K → 1M Context)

(Guards: cool CPU ≤ 72 °C between rungs; abort if CPU > 88 °C for 10 s, GPU > 83 °C for 10 s, or AC charger drops > 3 s. Always run --self-test-cpu and --self-test-cuda first to verify Q4_0 + BasinKV Sphere/Quest kernels pass.)

Rung	Mode & Context	Exact Command	VRAM / RAM Budget
1. 32K (ZHA + Q4_0)	32K tokens (ids128k-diverse.txt prefix)	strata8gb --tokens-file D:\perf500k\fixtures\ids32k-diverse.txt --max-context 36864 --kv q4_0 --use-df2 --use-zha --zha-pool 320 --vram-reserve-mib 96 --tail-skip 5 --prefill-batch 512 -n 128 --profile	~45 MiB ZHA VRAM, ~280 MiB host RAM
2. 128K (ZHA vs BasinKV)	128K tokens (ids128k-diverse.txt)	ZHA: strata8gb --tokens-file D:\perf500k\fixtures\ids128k-diverse.txt --max-context 135168 --kv q4_0 --use-df2 --use-zha --zha-pool 320 --vram-reserve-mib 96 --tail-skip 5 --prefill-batch 512 -n 128 --profile
BasinKV: strata8gb --tokens-file D:\perf500k\fixtures\ids128k-diverse.txt --max-context 135168 --kv q4_0 --use-df2 --use-basin --basin-resident 2048 --basin-index quest --vram-reserve-mib 96 --tail-skip 5 --prefill-batch 512 -n 128 --profile	BasinKV: ~60 MiB VRAM, ~1.1 GiB host RAM
3. 250K Stepping Stone	250K tokens (ids250k-diverse.txt)	strata8gb --tokens-file D:\perf500k\fixtures\ids250k-diverse.txt --max-context 262144 --kv q4_0 --use-df2 --use-basin --basin-resident 2048 --basin-index quest --vram-reserve-mib 96 --tail-skip 5 --prefill-batch 512 -n 128 --profile	BasinKV: ~95 MiB VRAM, ~2.1 GiB host RAM
4. 500K Target	500K tokens (prompt500k-prose.txt)	strata8gb --tokens-file D:\perf500k\fixtures\prompt500k-prose.txt --max-context 524288 --kv q4_0 --use-df2 --use-basin --basin-resident 2048 --basin-index sphere --vram-reserve-mib 96 --tail-skip 5 --prefill-batch 512 -n 128 --profile	BasinKV: ~65 MiB VRAM, ~4.25 GiB host RAM
5. 1M Context (8 GB VRAM + 31 GB RAM)	1,048,576 tokens (SphereIndex + optional NVMe spill)	strata8gb --tokens-file <1M_IDS_FILE> --max-context 1048576 --kv q4_0 --use-df2 --use-basin --basin-resident 2048 --basin-index sphere --basin-host-mib 10240 --basin-nvme D:\perf500k-v3\basin1m.bin --vram-reserve-mib 96 --tail-skip 5 --prefill-batch 512 -n 128 --profile	BasinKV: ~102 MiB total VRAM (18 MiB Q4_0 slab + 72 MiB SphereIndex + 12 MiB ring), 8.5 GiB pinned RAM

Report per rung: prefill tok/s, decode tok/s, bell_wait ms/tok, CPU MoE ms/tok, attn_kernel ms/tok, dflash2 accept %, swaps, MoE GPU slots, free VRAM MiB, and max CPU/GPU °C.

thumb_up
thumb_down