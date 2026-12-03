# Qwen3.8-Flash-Next TP=2

Two-host tensor-parallel serving over RDMA: native InfiniBand, RoCE v2, or USB4
cables as RoCE v2 devices ([below](#usb4)). It serves Q4 and full
Q8, AR and MTP, images, concurrent requests and history reuse. It needs
libibverbs and the build option `GUFO_ENABLE_TP2_RDMA` (off by default). Its
measurements are in [EXPERIMENTS.md](EXPERIMENTS.md#tp2), not in the published
one-host tables.

## Build

```sh
nix develop --inputs-from .#tp2-rdma -c cmake --preset gpu-tp2
nix develop --inputs-from .#tp2-rdma -c cmake --build --preset gpu-tp2 --target gufo

# Release binary with TP2
cmake --preset release -DGUFO_ENABLE_TP2_RDMA=ON
cmake --build --preset release --parallel 4
```

## Run

Start rank 0 first, and rank 1 within 30 s. `RANK0_ADDRESS` is where rank 1
reaches rank 0's TCP bootstrap. Both ranks need the same model files and the
same `--tp-control-token`, `--context`, `--prefill-chunk`, `--sessions`, MTP
settings and `--mmproj` use; the handshake names any setting that differs.
The ranks prove the token to each other by HMAC-SHA256 over fresh nonces, so
it never crosses the network, and rank 0 answers only a peer that proved it.
The channel is not encrypted (prompts cross it in the clear): keep the control
port on a trusted link.

```sh
# rank 0: public HTTP server
build/gpu-tp2/gufo serve llm --model "$MODEL" --speculative mtp --mtp-model "$MTP" \
  --tp-world-size 2 --tp-rank 0 --tp-bootstrap-port 18515 \
  --tp-control-port 18516 --tp-control-token SHARED_TOKEN --sessions 4

# rank 1: worker only, no public HTTP port
build/gpu-tp2/gufo serve llm --model "$MODEL" --speculative mtp --mtp-model "$MTP" \
  --tp-world-size 2 --tp-rank 1 --tp-bootstrap-host RANK0_ADDRESS \
  --tp-bootstrap-port 18515 --tp-control-port 18516 \
  --tp-control-token SHARED_TOKEN --sessions 4
```

The link uses port 1 of the host's only RDMA device; `--tp-rdma-device NAME`
and `--tp-rdma-port N` choose another. On InfiniBand it uses GID 0; on RoCE
(an Ethernet link layer) the port's RoCE v2 GID, preferring its IPv4 address's
GID. `--tp-gid-index` overrides that, and is needed when the port has several
candidates. Both ranks must use the same link layer. Each rank logs its choice as
`event=rdma_ready`. RoCE v2 is qualified over USB4 only.

### USB4

Two Strix Halo hosts linked by USB4 cables can run TP2 without network cards:
[thunderbolt-ibverbs](https://github.com/neuhaus/donnerkeule) (`main`)
turns each cable's DMA rings into RoCE v2 RDMA devices. Its write striping
spreads Gufo's single QP over every ring of every cable to the other host;
without it a QP stays on one ring (about 10 Gbit/s). With two 40 Gb/s cables
it reaches 44 Gbit/s one way. Load it with an IPv4 address on its
`roce_netdev` (a dummy netdev will do) and pick any of its devices:

```sh
sudo ip link add tbv0 type dummy
sudo ip addr add 10.77.0.1/24 dev tbv0 && sudo ip link set tbv0 up   # .2 on rank 1
sudo modprobe thunderbolt_ibverbs profile=linux_perf tbnet=prefer_rdma \
  bind_services=1 allocate_rings=1 start_rings=1 negotiate_native=1 \
  enable_tunnels=1 lanes=2 register_verbs=1 roce_netdev=tbv0 \
  native_write_striping=1
ibv_devices                        # usb4_rdma0 .. usb4_rdma3 with two cables
build/gpu-tp2/gufo serve llm ... --tp-rdma-device usb4_rdma0
```

Without `bind_services=1 allocate_rings=1 start_rings=1 negotiate_native=1
enable_tunnels=1` the driver logs "service binding disabled" and registers no
devices. To load it at boot, put the options in
`/etc/modprobe.d/thunderbolt-ibverbs.conf`.

Memory registration pins host memory, so `ibv_reg_mr` fails under a typical
8 MiB `memlock` limit. Run each rank with an unlimited limit:
`--ulimit memlock=-1` in a container (the
[user units](../../../../tools/systemd-user-service/) set it), or
`systemd-run --user --scope -p LimitMEMLOCK=infinity` (or `ulimit -l unlimited`
as root) on the host.

Both ranks produce output identical to InfiniBand. Against FDR InfiniBand
(ConnectX-3, PCIe 3.0 x4), Q4 with a 25.8k-token prompt prefilled at 1824
against 1892 tok/s and decoded at 32.6 against 34.5 tok/s; USB4 costs more
CPU (several cores in kernel workers) and latency per exchange. Check
`rx_speed` and `rx_lanes` in `/sys/bus/thunderbolt/devices/*/` after
plugging. On Strix Halo the links often train at 2 × 10 Gb/s (Gen2) from boot
and at 2 × 20 Gb/s (Gen3) after a replug. Gen3 is preferred, but the
driver's limit is about 10 Gbit/s per DMA ring, so Gen2 costs little
bandwidth: another Bosgame M5 pair reported 37.4 Gbit/s `ib_write_bw` at Gen2
on both cables.

#### Device windows over USB4

Device windows need the DMA-BUF verbs mode of thunderbolt-ibverbs `main`
(not its default), loaded on both hosts with
`dmabuf_verbs=1 dmabuf_push_done=1 dmabuf_credits=1` plus the Strix Halo
options in its `docs/STRIX_HALO_BOARDS.md`. It was first developed on the
`codex/gpu-verbs-checkpoint` branch. The driver rejects any DMA-BUF above
256 MiB, so Gufo exports each exchange window as its own DMA-BUF and memory
region. With it a GPU window registers as a DMA-BUF, the receiver's
posted windows arm SEND credits, and the sender skips the per-exchange PREPARE
round trip. The stock driver refuses `ibv_reg_dmabuf_mr`, so Gufo logs
`windows=host_write (ibv_reg_dmabuf_mr: Operation not supported)` and runs as
before; the driver mode never changes results, only exchange latency.
Both ranks must run the same Gufo build (bootstrap wire version 8) and agree on
the driver mode, or the pair falls back to host windows.

`qwen38_flash_next_tp_batched_probe --allreduce-bench N` times the exchange,
checks every sum exactly and prints the transport. fuzzy/misty, two USB4
cables, p50 of 1000 exchanges per size, alternating runs, all sums verified:

| Rows | Host windows (write) | Device windows (send, credits, direct post) |
| ---: | ---: | ---: |
| 1 | 32.0 µs | 29.5 µs |
| 2 | 41.8 µs | 31.8 µs |
| 8 | 54.6 µs | 45.6 µs |
| 512 | 1419 µs | 1316 µs |

On the stock driver (host windows) with the final build, the same probe gave
31.4, 40.9, 51.3 and 1443 µs on rank 0 (one run).

End to end on the stock driver (host windows), Q8 MTP, greedy, an empty prompt
cache per server start, three starts each of the branch and its base,
alternating: all four short and all four long (4.9k to 12k tokens, 384-token
answers) outputs equal the previous build's token for token. Median short
decode was 41.3 to 45.4 tok/s on the branch against 42.3 to 45.8 on its base;
a 3.2k-token prefill took 2.63 s on both (the first start of a session 2.93 s
for the branch), and the four long prefills differed by less than run-to-run
noise (for example 12k tokens: 8.47 to 8.76 s against 8.40 to 8.59 s, one base
start 13.3 s). The deferred send completion and the yielding spins therefore
cost nothing measurable on the host path.

The probe's lower exchange latency need not show up end to end. On another
Bosgame M5 pair (donnerkeule `main` e03d836, Q4 MTP, one server start each),
device windows gave 52.9 tok/s greedy decode and 2,232 tok/s prefill against
54.5 and 2,165 with host windows, which is no clear difference.

Three things that broke a boot-time setup (Ubuntu 26.04, rdma-core 61.0):

- `insmod` of a built `thunderbolt_ibverbs.ko` fails with "Unknown symbol"
  unless `ib_core` and `ib_uverbs` are loaded first
  (`modprobe -a ib_core ib_uverbs`); `modprobe` of an installed module loads
  them itself.
- rdma-core's `60-rdma-persistent-naming.rules` renames the new devices, which
  broke their uverbs nodes. Copy it to `/etc/udev/rules.d/` and add
  `KERNEL!="usb4_rdma*"` to its `rdma_rename` line.
- The devices register only after both hosts have loaded the driver. After a
  reload on both hosts this took more than 180 s, so a fixed sleep is not
  enough: wait for `ACTIVE` in `/sys/class/infiniband/<device>/ports/1/state`,
  and let the supervised ranks keep retrying.

On a kernel that does not export `tb_ring_throttling()` (Ubuntu 26.04's
7.0.0-38 does not; mainline 7.2.15 does, so it needs no rebuilt
`thunderbolt` module), the driver logs "optional tb_ring_throttling() helper
unavailable; using stock NHI interrupt throttling" and ignores
`nhi_interrupt_throttle_ns`, so the rings keep the stock 128 µs interrupt
throttling and decode is bound by the exchange latency. There, `ib_write_lat`
measured a typical 65.3 µs per exchange for both 64 B and 16 KiB, and
`ib_write_bw` 31.86 Gbit/s. With a rebuilt `thunderbolt` module that adds
the helper, plus donnerkeule's kernel patch
`0004-thunderbolt-nhi-clear-pending-before-unmask.patch`, it measured 8.5 µs
(64 B), 28 µs (16 KiB) and 40.5 Gbit/s. One greedy Q8 + MTP request then
decoded at 42.8 instead of 34.7 tok/s (median of three runs each, both with
the MTP draft policy on its one-session costs; see gufo-org/gufo#258). Check
`dmesg` for that line.

Chat and raw completions (including `ignore_eos`), sampling, streaming, stop
sequences, tool calls, images (`--mmproj` on both ranks), cancellation,
`--request-timeout-ms`, history reuse and the disk cache work as on one host.
Rank 0's cache decides what is kept; each rank holds its own half of every
checkpoint, so give both ranks the same `--cache-ram-bytes`, `--cache-disk` and
`--cache-disk-bytes` (rank 1 keeps its half under `--cache-disk`/`tp2-peer`).
The pair also opens a bulk TCP connection on the control port plus one, from
rank 1 to `--tp-bootstrap-host`, so a firewall must allow both ports.
Cancellations and timeouts take effect between model calls, so a long prefill
stops at its next chunk. Up to `--sessions` requests run at once, their
decoders batched; more wait up to `--max-pending`, the rest get HTTP 429.

Limits:

- A disagreement fails its request with HTTP 500. A lost peer or link makes
  both ranks exit with status 1; rank 0 first turns `/ready` red and gives
  failed requests a second to report. Run both ranks under a supervisor that
  restarts them (for example systemd `Restart=always`): each waits about 30 s
  for the other before loading the model, so restarted ranks pair up again.
  A peer that exits is noticed at once and a host that vanishes after about
  25 s; a living peer that falls behind, for example while its n-gram reads
  wait on a throttled SSD, is waited for up to 3 minutes.
- Each session holds a full-context state on each rank. Full Q8 (six `Q8_0`
  shards, which do not fit one host) at 262,144 tokens uses 87 GB of each
  host's 127 GB GPU memory with four sessions and 103 GB with eight. Nine
  failed to load on rank 0 (`text runner request-state claim exceeds state
  capacity`) while rank 1 loaded nine at 107.5 GiB.
- Logits differ slightly from one host's (reduction order; see the
  measurements in EXPERIMENTS.md), so a close choice can go the other way. In
  the `tool-reasoning` suite's case with `<|im_end|>` inside a tool argument,
  one host writes a native `<tool_call>` (logit 18.83 against 17.19 for the
  client markup `<`) and TP2 the client markup (17.68 against 18.49);
  `qwen38_flash_next_tp_probe --top N --prompt-file FILE` shows such a choice
  on either. The `tool-parameter-order` suite's `messages_12` and
  `responses_12_omitted` cases are another: after `<parameter=action>` the
  model weighs `update`, which the suite expects, against `get` almost evenly.
  One host scores `update` 25.27 and `get` 24.57, TP2's probe 24.35 and 23.79,
  both with `list` far behind (21.7). Sampled at temperature 1 (100 requests
  each) `messages_12` gives `update` with `completed` 54% and `get` 41% on one
  host, 51% and 45% on TP2; the passing `chat_12` gives 64%/26% and 63%/30%.
  The distributions agree within sampling error, so TP2 is not skewed; greedy
  decoding only breaks a near tie, and the TP2 server breaks it toward `get`
  although the probe's single-step prefill picks `update`.
- Where TP2 is still behind one host (gaps to close, not design choices):
  - No in-pass prompt checkpoint (`PrefillThrough`): the last prefill pass
    stops at the checkpoint boundary and captures there.
    `tp_executor_test` fails when the TP2 wrapper turns off a runner
    capability that is not listed there as such a gap.
  - No mid-pass prefill rollback (`prefill_rollback`; so far only Qwen 27B's
    runner offers it): a cancelled prefill finishes its pass on both ranks.
  - A paired prefill chunk computes every row of the final layer, where one
    host skips the rows nothing reads.

## Design

**Partition.** Both hosts hold the whole checkpoint and each loads its share of
the split weights. Every routed and shared expert's intermediate dimension is
halved on quantization-block boundaries (a routed down projection in a 256-value
super-block type is refused at load); every rank computes all selected experts
on its half. Each GDN layer's 16 key heads and the 48 value heads that read them
(value head h reads key head h % 16) and each attention layer's two KV heads
with their query heads are split, and each rank keeps only its heads' KV cache
and recurrent state. The indexer, draft block, HC, embedding, PLE, and vision encoder are
replicated. A greedy draft scores only its rank's half of the Q8_0 LM head and
exchanges argmax candidates in one all-reduce row (`SplitArgmaxPart`); target
rows, prefill tails, and sampled drafts also score half of the 248,320 Q8_0 LM
head rows per rank and assemble full logits via `ScoreOutput` /
`TwoRankGatherHalves`. Logprobs and request-vocabulary subsets still use local
slices or full weights when needed.

**Exchange.** Each mixer block and each MoE ends in one exchange of partial
sums, 10 KiB per decode row. A stage kernel copies the partial to host memory
and raises a flag; a communicator thread writes it into one of the peer's three
receive windows with an RDMA write with immediate data, whose arrival is the
readiness signal; a one-wave kernel holds the stream until it arrives, and the
GPU adds the peer's partial straight from the window. The host queues a whole
forward without waiting. The rotating windows need no acknowledgement provided
the add of exchange k is queued before exchange k+2 starts. A window holds one
prefill batch's partial (48 MiB for 4,224 rows); loading refuses a batch that
would not fit. Each exchange
header carries the call's scope, an ordinal and the byte count; a mismatch
poisons the communicator. A sum of two operands keeps both ranks bit-identical;
TP2 and one host differ by reduction order. HIP graphs are off under TP2.

**Device windows.** When both ranks can register GPU memory with the RDMA
device as a DMA-BUF (`ibv_reg_dmabuf_mr`), the three windows live in uncached
device memory and each exchange is a SEND with immediate data into a receive
the peer posted for that window, instead of a write into host memory. A window's
receive is posted when its previous use has been read: when this rank sends
the exchange two before the window's next use, after the add that last read it.
The partial starts at the window (direct placement into GPU memory needs a
page-aligned offset), so there is no header: the completion's length (padded to
32 bytes) and an immediate derived from the call's scope and the exchange's
ordinal replace the header's size and identity checks, and a mismatch poisons
the communicator as before. The stage kernel writes the send window and the
NIC reads it, and the NIC writes the receive window and the add reads it, with
no cache between them; hence the uncached allocation.

The ranks agree on the placement during the bootstrap and log it in
`event=rdma_ready` as `windows=gpu_send`. If either rank's device refuses the
registration, both keep the host windows and writes with immediate data of the
sections above and log `windows=host_write (reason)`, for example
`ibv_reg_dmabuf_mr: Operation not supported` on the stock USB4 driver. No option
selects it. The bootstrap's wire version is 8: a rank running an older build
refuses to pair, so **both hosts must run the same build**.

**Waiting.** An exchange finishes when the peer's partial has arrived and this
rank's *earlier* sends have completed, not its own: that completion follows the
peer's acknowledgement (host windows) or placement report (device windows),
both after the partial arrived. The send window is reused three exchanges
later, after the next exchange has collected the completion, and a failed send
fails that next exchange. The communicator's spin waits yield the CPU every 64
iterations: a thread spinning on a core holds off the per-CPU kernel worker that
finishes the USB4 driver's ring completions for a scheduler slice, which showed
up as exchange tails of about 3 ms once direct placement removed the round trip
before each send.

**Prefill overlap.** A prefill step of up to 8,448 tokens runs as two trunk
batches a layer apart (one batch under 384 tokens), so each batch's exchange
crosses the link while the other computes; the results equal two steps of
those sizes bit for bit. The split falls a multiple of 128 rows into the
step: sparse attention groups four queries from the start of each batch, so
a split elsewhere regroups them and changes the same prompt's logits with the
pairing.

**Rank 1 as executor.** Rank 0 runs the ordinary scheduler, runner pool and
continuation cache through `TpMirroredRunner`. Just before each call that
changes model state, it sends the call to rank 1 over an authenticated TCP
control channel; rank 1's `TpExecutor` makes the same call on the same state,
and both ranks meet in the call's exchanges. Token selection reads only logits
and stays on rank 0. A request opens with `kSingle` (prompt, sampling
configuration and prepared images) and closes with `kEnd`. Mirrored calls:

- prefill chunks, single and batched advances, and single and batched
  multi-token MTP cycles. A cycle carries rank 0's sampler draw state so both
  ranks draw alike, and rank 0's draft count, so both ranks run cycles of the
  same width even when their acceptance histories disagree; a greedy batch
  carries one draft count for the whole batch, a sampled one each member's. A
  request with tools or a response format sends rank 1
  what its constraint was built from (tools, response format, tool choice),
  and rank 1 builds the same constraint with the same code, so it judges
  drafts as rank 0 does; a constraint without that source decodes one token
  at a time. A request with a reasoning budget sends its token count, and rank
  1 rebuilds the budget from it and the prompt, so both ranks force the same
  reasoning end. A prefill chunk carries how many prompt tokens past it the
  runner may read ahead, so both ranks prefetch the next chunk's n-gram rows
  across cache checkpoints;
- state resets, and binding a state to its request's prompt context (images
  can reset the state);
- what the cache does to a slot (begin restore, validate, reconcile, copy out,
  prefix reuse, cancellation preparation); those that change a slot are
  acknowledged by rank 1 before rank 0 continues.

Every model call binds the communicator's scope to its instruction's index on
both ranks. Rules the compiler does not enforce: every state-changing call must
pass through the wrapper; a request's cancellation check is never passed to the
model session, which could strand rank 1 inside an exchange; TP2 must not
change the cache's boundaries.

**Cache.** Rank 0 runs the ordinary component cache, using only its optional
disk-tier hooks (below), over
`TpMirroredRunner::PairAdapter`. The adapter's components are rank 0's, then
rank 1's under ids offset by `kPeerBase`, then one private `kProducer` holding
the process nonce and the request that produced the state. Everything above it
(retention, eviction, branch points, the disk store) therefore sees one model
with twice the components, and a checkpoint holds both halves or neither.

Rank 1's components hold references, not bytes: 16 bytes per row (and per
private state) naming an entry of rank 1's `TpPeerStore`. A capture sends
`kStash` by the control channel, after the forwards that produced the rows;
rank 1 copies its rows into pinned backing from its own model pool under rank
0's random key. A restore sends `kLoadStashed` for each run of rows of one
entry, only between an acknowledged begin-restore and its validate. Rank 1 runs
both inline, in channel order, and neither is answered: rank 0's cache keeps up
to 16 transfers in flight, and a reply for each cost a LAN round trip per 16
(about 0.27 s for an 18.5K restore). A failed stash leaves its key missing; a
failed load makes the restore's validate refuse. When rank 0's cache drops a
reference payload, its owner sends `kRelease` on `TpBulkSocket`, a second TCP
connection proving the control token, which also carries rank 1's descriptors
when the pair connects. A release frees rank 1's RAM copy; one that overtakes
its stash applies once the stash arrives.

Rank 1's disk tier (under `--cache-disk`/`tp2-peer`) mirrors rank 0's. Rank 0's
cache writes rank 1's references into its own disk files, so rank 0 tells rank
1 which files hold which keys, through three optional hooks the component cache
offers (`ComponentCacheResources::disk_opened`, `disk_published`,
`disk_removed`, the last one the disk store's removal observer). Once a
checkpoint is durable, and before its payloads are released, rank 0 reads the
references in each newly written rank-1 file back and sends `kPublished` with
the file id and its keys; when the store unlinks one, by retirement or
reclamation, it sends `kRemoved`; at startup it sends `kLive`, the files it
still has. Rank 1 writes a half to disk once a published file names it and
deletes it once none does, so it needs no eviction policy of its own: rank 0's
`--cache-disk-bytes` bounds both. Its file-to-key index (`files.idx`, checksummed
records) survives restarts. When rank 1 loses rank 0 it waits up to 5 s for
queued writes before exiting. Under pool pressure rank 1 frees the RAM copies
of written entries first, then spills its least recently used live entries to
disk. A load of an entry rank 1 no longer holds fails its validation, and rank
0's cache drops that checkpoint (RAM) or disk file and computes the state
again.

Only keys, releases and file notices cross the network, so the bulk connection's rate (the
LAN route to `--tp-bootstrap-host`; `tbv0` is a dummy interface) no longer
bounds captures and restores. Before this, rank 1's half crossed it in full:
on Q4 over 2.5 Gbit/s Ethernet that added 0.6 s to a 1K prompt's TTFT, 3.0 s
to a 32K prompt's, and made an 18.5K RAM restore 3.4 times slower than rank 1
keeping its own half.

Rank 0's disk files hold rank 0's half and rank 1's references, and carry a TP2
marker and both ranks' layouts in their identity, so a one-host server does not
restore them; rank 1's disk entries carry a CRC-64 checked before a load.
A restore validates on both ranks; a failure on either is a miss (the slot is
reset on both and prefilled). A checkpoint from a request rank 1 rejected in
this process is refused at validation by its `kProducer`.

**Agreement.** Both ranks digest every call and its result; `kEnd` carries rank
0's digest and call count, and rank 1 fails the request on a difference. Under
greedy decoding rank 1 also checks its own argmax against every token rank 0
advances. Checkpoints and released states are reused at once, as on one host;
a request that reuses what an unjudged request left fails too if rank 1 later
rejects that request, however long that request stays open, and a rejected
request's states and checkpoints are not reused.

## Upstream integration, October 14, 2026

The cache-integration branch and upstream main through `942999e7` are merged
with the RDMA head and expert partitions retained. Packed Q8 decode inputs,
vectorized residual additions, padded SSM output rows, mapped PLE rows and
fused HC inject work also serve TP2. SSM padding retains the rank's 3072-wide
projection tile plan, and packed decode rows use its actual value-head width. Inject work runs after the rank reduction. Weight placement measures
and uploads the same partition-aware traversal, including temporary gathers.

Upstream's wave-owned paired gate/up kernel serves Q4_K and Q5_K. Q8_0 pairs
keep their signed-byte staging and wave pairing; both 64- and 128-row tiles
remain available. The routed oracle checks both widths, including ragged TP2
output and input partitions, against unchanged numerical limits. Down
projections address the separate 64-row map rather than the leading 48-row map.

In-pass checkpoints remain disabled in the TP wrapper. Deferred MoE residual
fusion stays on the single-host path, where it cannot bypass a required rank
sum. The coordinated rank snapshots of that merge are gone; see
[the November integration](#upstream-integration-november-7-2026).

The configurable CQ spin budget is saved separately on
`codex/wip-tp2-transport-experiments` and is not part of this merge; the DMA-BUF
device windows are ([Design](#design)).

## Upstream integration, November 7, 2026

Upstream removed the generic continuation cache and every runner snapshot call,
so TP2 moved onto the component cache ([Design](#design)). This retires
`tp_disk_store`, rank 1's snapshot table, rank-specific disk files and the
snapshot gate; captures no longer take the call mutex. Control protocol v21
drops the snapshot and persist operations and adds begin restore, validate,
reconcile and copy out, and the handshake no longer compares disk settings.
`kMaxComponents` and `kMaxReferences` in `src/runtime/cache/disk.cpp` are raised for a
pair's doubled components, the only change to the cache itself.

Upstream's wide verification (`ForwardWide`) runs under TP2 with each rank's
head widths. The prefill chunk returned to 4096 tokens upstream, so TP2 needs no
chunk of its own.

## Tests and probes

- `tp_control_test`, `tp_executor_test` (label `tp2`, in the CPU suite): the
  protocol, and the real scheduler and pool on rank 0 against an executor on
  rank 1 with a toy model, for every request kind, divergence and reuse rule,
  through the real component cache: captures and restores of both ranks' state
  through rank 1's store, their failure on either rank, eviction, and a
  restart from disk.
- `tp_peer_store_test` (label `tp2`, in the CPU suite): rank 1's store: loads
  in part, release with and without a disk tier, recovery, a corrupt disk
  entry, and eviction under pool and disk pressure.
- `qwen38_flash_next.tp_partition` and the attention, projection and routed
  operator tests: the split against the full kernels.
- `qwen38_flash_next_tp_probe` (`gpu-tp2`): prompt, decode and logit
  comparison on both ranks; `--split N` checks that a prefill does not depend
  on its steps (every layer's MoE input and output, and the logits, bit for
  bit), `--decode-tail K` compares decoding the last K tokens with
  prefilling them, and `--split S --decode-span D` prefills the rest on top
  of D decoded tokens, as a request reusing a decoded reply does.
- `qwen38_flash_next_tp_batched_probe` (`gpu-tp2`): batched against serial
  decoding on both ranks without the serving stack; `--prefill-chunk N` and
  `--prefill-interleave` prefill as the serving pool does under concurrency;
  `--allreduce-bench N` times the exchange.
  Its `prefill_tokens_per_s` times a cold prefill straight after the model
  load. The full Q8 checkpoint (176 GB) exceeds a host's 124 GB of RAM, so
  the load leaves the PLE n-gram rows that prefill reads from the model file
  out of the page cache. In many runs the first one or two 2048-token passes
  then take about twice as long (2.5–2.7 s against 1.38 s) with the same rows
  read, and the run reports 10–20% less; separate stalls reach 300 tok/s.
  Compare builds by the median of runs alternating between them, not
  by single runs. `model-bench.py` warms each server before its timed rows.
- `tools/bench/model-bench.py` launches both ranks through a `gufo.tp2`
  overlay in `bench.json` (`remote_host`, `bootstrap_host`, ports, token,
  container and binary); it runs the single-user and users tables, with the
  container `gpu-tp2` build over USB4 (the Nix build lacks its RDMA provider).
  Without a container, a `.#tp2-rdma` build also runs over USB4 with
  `LD_LIBRARY_PATH` pointing at the host's `libibverbs.so.1`, `libnl-3` and
  `libnl-route-3`, so that the host's libibverbs loads its matching USB4
  provider. This was reported on rdma-core 61.

## Qualifying a change

On both hosts, from one commit (record it and the binary hash):

1. The format check on a fresh copy of the tree, and the CPU suite and TP2
   tests above with no skips.
2. Two hosts, Q4 and Q8, AR and MTP, greedy: outputs repeat, AR and MTP agree,
   and a prompt of over 30K tokens works (several full prefill steps).
3. Seeded sampling reproduces; streaming, stop sequences, a tool call and
   client disconnects during decode and prefill behave as on one host.
4. A multi-turn cached chat restores its whole prompt on replay; cached token
   counts match one host (outputs may differ after a few turns).
5. Two, four and eight concurrent requests, AR and MTP, each equal their
   one-at-a-time output, seeded sampled ones too; the queue bound returns 429;
   a long prefill runs beside decoders.
6. Images: a request, its cached repeat, a follow-up and two images in one
   request match one host's answers.
7. Disk cache (`--cache-disk` on both ranks): after both ranks restart,
   `tools/serving/check-continuation.py --restore` restores its greedy cases
   from disk with the same outputs.
8. Killing rank 1 mid-request returns 500 promptly, and rank 0 then exits
   with status 1; killing rank 0 makes rank 1 exit with status 1. SIGTERM
   stops either rank promptly.
9. For speed, report the median of several warm requests.

## Open

1. **Short prompts over USB4**: a fresh 2K prompt prefills more slowly than on
   one host (1,300 against 1,492 tok/s, Q4 AR). On September 29, apparently
   still over the ConnectX link, the pair reached 1,541 tok/s there.
2. **Q8 MTP with several users**: at C8 it trails AR (117.7 against
   131.8 tok/s), and its rates vary by up to 17% between server starts.
3. **Q4 perplexity drift**: TP2 Q4 now scores 2.1182 against 2.1093 on
   September 27 on the same WikiText-2 windows; not attributed.
4. **MTP oracle**: `--mtp-audit` fails its round 9 wide-attention check by a
   relative RMS of about 1e-6, on builds before and after the Q8 expert route.
5. **Seeded sampling after upstream merges**: one seeded case changed output
   after a merge of upstream `main` in late September; not attributed.
6. **Q8 against an official reference**: Gufo and llama.cpp differ by KL
   about 0.09; which is closer to the original model is open.
7. **`tool-native-schemas` after a reused reply**: its literal-history case
   reuses a live state whose 24 reply tokens were decoded, then prefills the
   tool result. Under TP2 the model then adds a warning after `DONE`
   (end-of-text -2.61 against `\n\n` -0.13; one host: -0.31 against -1.36;
   a fresh TP2 prefill of the same 408 tokens: -0.51 against -1.07). Rank
   kernels are not the cause: `tp_probe --decode-tail 60` on that prompt
   differs from prefill by at most 4.61 logits under TP2 and 3.81 on one
   host, bit-identical between the `rdma` build of `0b6978aa` and the
   integration. That `rdma` build fails the same isolated replay; it passed
   the suite only because earlier cases left it a different checkpoint.
   `tp_probe --split S --decode-span D` measures the reuse directly: it
   prefills S tokens, decodes D, prefills the rest and compares the final
   logits with one prefill (Q4, AR, this prompt). Decoding a single token
   already moves them by up to 2.24 on one host and 3.24 under TP2; 12 tokens
   3.49 and 4.22; 24 tokens 3.03 and 2.88. A prefill split alone is bit
   exact on both. The decode/prefill difference is a property of the shared
   kernels, not of the split; TP2 changes its direction here and tips a
   close choice.
8. **Shared-expert fusion with routed MoE (`Option 3`, roadmap)**: skipping the
   shared expert was measured at up to `+4.5%` AR C1 and `+9.8%` C4, because
   doing so removes reading its weights. In TP=2, `shexp_gate` / `shexp_up` /
   `shexp_down` are already split across ranks (`320` rows per rank, ~`2.61 MB`
   per trunk layer), and upstream `decode_overlap_` regresses C4 by `−4%` from
   CU/stream contention. Fusing the split shared expert as an extra active slot
   (weight `1.0`) inside routed MoE kernels (`mul_mat_vec_moe_grouped`,
   `mul_mat_vec_q_moe`, `RoutedF16GEMMKernel`) still reads those `2.61 MB/layer`
   weights from DRAM, so realistic net gain is `~+1.0–2.0%` AR C1 and
   `~+1.5–2.5%` Q8 C4 (and complex on `UD-Q4_K_XL` where shared vs routed
   quantization types can differ). Deferred until a clean Q8 MoE pass justifies
   touching the shared routed MoE kernels.
## ROCm 10.1 upstream integration

The integration through upstream `eb1d52e6` (#894) uses the pinned ROCm 10.1 toolchain.
The `tp2-rdma` package and development shell retain RDMA support and select the
same patched ROCr runtime as the default package. Build and run inside a Linux
container; within it, use `nix develop .#tp2-rdma` and the release preset with
`-DGUFO_ENABLE_TP2_RDMA=ON`. Benchmark the release executable, rather than an
assertion-enabled operator-test binary.

The USB4 userspace provider must match the selected libibverbs private ABI.
The pinned rdma-core 65 requires a provider built against that version; the
older `rdmav34` provider cannot be reused. This is a userspace dependency
change and does not require replacing the kernel driver.

Q8 inject weights follow upstream's F32 conversion on both ranks. Gathered
rank-local alpha/beta projections expand Q8 rows to F32 before narrowing to
F16, matching the full-model conversion. Side-stream shared-expert work is
joined before reduction, including the non-owner's output clear. Attention
and SSM launches retain rank-local geometry and row-independent arithmetic.

Confidence-gated draft termination remains single-host. TP2 uses rank 0's
mirrored draft plan, retaining its existing controller for unplanned cycles;
independent confidence decisions could give the ranks different collective
sequences. Unused confidence computation and readback are skipped on this
path. Both ranks must run the same protocol version: version 22 carries the
requested logprobs count, including the distinction between absent and zero.

Upstream's register-resident routed prefill kernels (#890) pair gate/up only
for Q4_K and Q5_K. Q8_0 expert gates therefore take the separate WMMA gate and
up projections on the routed tile map in prefill as in decode batches; the
down projection uses the shared 128-token map whenever the gate pairs. The
fork's earlier paired Q8_0 kernel with adaptive 64/128-token tiles was
dropped with upstream's rewrite of that kernel. Only the expert-local
combine of a decode batch (`MoePart`) joins the next HC mixer's single launch
(#894) under TP2; the combine after the all-reduce keeps its own launch.

The TP wrapper forwards rendered prompts for the shared template/token-count
APIs. Request `cache_persist=false` reaches the scheduler on TP2 as well as on
one host, so rank 0 does not persist that checkpoint.
Linux-only TP control sources are excluded from Windows builds;
this does not add a Windows RDMA backend.

## Upstream alignment and split LM head (December 1, 2026)

As of December 1, 2026, the TP2 branch builds directly on `upstream/main`
(`74e1c5cf`) plus three upstream seam PRs opened against `gufo-org/gufo`:

- PR #1559: `MixerHeads` parameterization in `device_model` and `Executor`.
- PR #1560: `DiskStore::SetRemovalObserver` and raised manifest limits
  (`1024` components, `262144` references).
- PR #1561: `Stages` lifecycle and `ReduceOutput` hooks (`kNoDecodeGraphs`,
  `kNoDecodeOverlap`, `kReduceOutputs`).

TP2-only implementation is isolated into sibling files (`kernels_tp.hip.cpp`,
`executor_tp.cpp`, `device_model_tp.cpp`, `src/cli/serve/tp_serve.{hpp,cpp}`)
to keep merge conflicts with upstream `main` localized. Rank startup logs
`event=rdma_ready` with device/port/link/GID/MTU/window mode, and peer-store
recovery (`tp_peer_store.cpp`) runs parallel restore/pre-warming and read-ahead.

On Fedora 43 (`kernel 7.3.6`) with `thunderbolt-ringfix/7.3.6.2`, `usb4_rdma0`
with DMA-BUF device windows (`windows=gpu_send`) reached queued all-reduce p50
latencies (`tp_batched_probe --allreduce-bench 200`) of 29.1 µs (10 KB),
29.8 µs (20 KB), 35.3 µs (80 KB), and 753.8 µs (5 MiB). Splitting the 248K
Q8_0 LM head (`ScoreOutput`, `TwoRankGatherHalves`, `AssembleSplitLogits`)
for AR decode, MTP verification, prefill tail, sampled drafts, and batched
decode improved both Q4 and Q8 throughput on `gpu-tp2` with identical greedy
checksums (`sha256=d7990aa3478e925d` Q4, `011196ea49ecbc8b` Q8) and unchanged
Q8 disk-cache restart parity (`16,404` cached tokens restored in `155.2 ms`,
rank 1 recovered `2,289` files / `472,842,752` bytes):

### Q4 (`UD-Q4_K_XL` + shared Q8_0 MTP)

| Workload | Step 4 baseline (`a8f2d9a8`) | Final `bench_tp2.py` | Warm 3-run median | Gain |
| --- | ---: | ---: | ---: | ---: |
| AR greedy (256 tokens) | 40.72 tok/s | 42.73 tok/s | 43.19 tok/s | +4.9% (+6.1% warm) |
| MTP greedy (256 tokens) | 84.29 tok/s (85.45–86.01 warm) | 86.82 tok/s | 88.67 tok/s | +3.0% (+3.7% warm) |
| MTP sampled (256 tokens) | 58.21 tok/s | 60.07 tok/s | — | +3.2% |
| C4 MTP concurrent | 125.97 tok/s | 128.11 tok/s | 131.54 tok/s | +1.7% (+4.4% warm) |
| Prefill 4K / 16K / 32K | 1993.13 / 2110.04 / 2225.74 | 1998.87 / 2109.60 / 2226.28 | 1989.97 / 2110.85 / — | ±0.3% |

### Q8 (`Q8_0` + shared Q8_0 MTP)

| Workload | Step 4 baseline (`a8f2d9a8`) | Final `bench_tp2.py` | Gain |
| --- | ---: | ---: | ---: |
| AR greedy (256 tokens) | 31.05 tok/s | 38.22 tok/s | +23.1% |
| MTP greedy (256 tokens) | 68.10 tok/s | 73.76 tok/s | +8.3% |
| MTP sampled (256 tokens) | 54.30 tok/s | 57.91 tok/s | +6.6% |
| C4 MTP concurrent | 104.33 tok/s | 114.26 tok/s | +9.5% |
| Prefill 4K / 16K / 32K | 1728.42 / 1883.77 / 2053.69 | 1748.62 / 1884.99 / 2046.06 | ±1.2% |
| Disk restore (16K, restart) | 152.2 ms (`0.720 s` wall) | 155.2 ms (`0.721 s` wall) | parity |

Follow-up decode experiments evaluated against this baseline — fusing
`WaitValue`+`AddRowsBroadcast` (`WaitAndAddPartial`, neutral `+0.06–0.3%`),
standalone `decode_prefetch_` without `decode_overlap_` (`-2.2–4.1%` / higher
variance), and graph-safe TP=2 HIP decode graphs + `ple_split` overlap
(`43.21 vs 43.19` AR, `88.69 vs 88.67` MTP) — showed no net gain and were
reverted ([EXPERIMENTS.md](EXPERIMENTS.md#tp2)), keeping the TP2 runtime path
simple and memory-/RDMA-bound without graph-capture divergence.

### Upstream `v0.39.0` integration (`ca42c176`)

On December 2, 2026, upstream `v0.39.0` (`ca42c176`, on top of PRs #1559/#1560/#1561)
was merged into the TP2 fork:

- Aligned TP2 serving and test layout with `#1558`/`#1575`: moved
  `tp_{bulk,control,executor,peer_store}.{hpp,cpp}` to `src/serving/text/` and
  `tp_{control,executor,instruction_latency,peer_store}_test.cpp` to
  `tests/serving/text/` (keeping `src/cli/serve/tp_serve.{hpp,cpp}` beside
  `serve.cpp`).
- Split `TpExecutor` out of `src/serving/text/tp_executor.cpp` into
  `src/serving/text/tp_executor_worker.cpp` +
  `src/serving/text/tp_executor_detail.hpp` so all TP2 units stay below the
  `#1557` 3,000-line file cap.
- Upgraded `TpPeerStore` (`files_` and `Live()`) to `std::unordered_map` /
  `std::unordered_set` keyed by `cache::DiskFileHash` (`#1551`), giving $O(1)$
  rank-1 disk-index lookups and reconciling `2,289` live files (`472,842,752`
  bytes, `0` dropped, `6 ms` pre-warm).
- Verified all repository CI gates (`check-format.py`, `check-source-layout.py`,
  `check-extension-api.py`, `check-extension-isolation.py`, `check-rust-abi.py`,
  `check-dependencies.py`, `check-target-graph.py`, `check-docs.py`), 19/19
  CTests, bit-identical two-host `qwen38_flash_next_tp_probe` (AR & MTP) and
  `qwen38_flash_next_tp_batched_probe --width 4` outputs, and full `bench_tp2.py`
  qualification:
  - Q4 (`sha256=d7990aa3478e925d` greedy match): `42.54` AR greedy, `86.32`
    MTP greedy, `60.02` MTP sampled, `132.07` C4 MTP (`+3.1%`),
    `1981.27 / 2106.86 / 2217.99` tok/s 4K/16K/32K prefill.
  - Q8 (`sha256=011196ea49ecbc8b` greedy match): `38.12` AR greedy, `73.52`
    MTP greedy, `57.77` MTP sampled, `113.88` C4 MTP,
    `1747.43 / 1883.97 / 2053.46` tok/s 4K/16K/32K prefill; Q8 disk restore
    `151.7 ms` (`0.767 s` wall, `16,404` cached tokens).

### Streaming column extraction and cooperative RDMA weight upload

Model loading on asymmetric NVMe hosts (fast SSD on rank 0 vs thermally
throttled / aged-cell SSD on rank 1) was previously bottlenecked by rank 1
reading full model shards at ~350–500 MB/s while rank 0 finished loading in
~25–33 s and idled for ~110–170 s, compounded by `GatherColumns` reading 100%
of column-split projections with temporary GPU buffers, `stager.Finish()`
stalls, and `hipMemcpy2D`, plus `kReaders = 16` oversubscribing NVMe queues.

- Added streaming CPU range packing (`WeightUpload::CopyColumns` / `CopyDual`)
  and tuned `WeightUpload` to `kReaders = 4` in
  `src/runtime/hip/weight_upload.{hpp,cpp}`, eliminating temporary GPU buffers
  and `Finish()` stalls in `GatherColumns`, `CopyExpertRows`, and
  `SplitMtpProjection`.
- Added `Communicator::TransferBulk` (`verbs.cpp`) reusing the 48 MiB RDMA
  windows for unequal-size host and device bulk exchanges.
- Added adaptive cooperative weight distribution (`DeviceModel::UploadShards`,
  logging `event=tp_weight_load` via `Model::DescribeTpLoad`): probes each
  rank's SSD speed, delegates all reads to the fast rank when asymmetry
  exceeds `2.5x` (double-buffered peer staging overlapped with disk I/O), or
  splits layers 50/50 bidirectionally on symmetric SSDs.
- Verified with synthetic bit-exact GPU unit tests (`wide_verification_test`),
  28/28 CTests, bit-identical two-host probes (`tp_ar` `39.49 s`, `tp_mtp`
  `39.56 s`, `tp_batched --width 4` `37.18 s`), and full `bench_tp2.py`
  qualification:
  - **Q8 MTP load**: `202.79 s → 47.61 s` (`4.26x` faster; `tp_weight_load`
    `mode=rank0_reads`, `45.24 s`, `r0_probe_mbps=3214.1`,
    `r1_probe_mbps=291.4`); **Q8 Disk Restore load**: `205.27 s → 48.61 s`
    (`4.22x` faster, `cache_restore_ms=150.3 ms`); **Q8 AR load**: `45.57 s`.
  - **Q4 MTP load**: `138.04 s → 35.58 s` (`3.88x` faster); **Q4 AR load**:
    `33.9–34.2 s` (`tp_weight_load` `32.57–32.72 s`).
  - Rank 1 NVMe peak controller temperature dropped from `97.85 °C` to
    `61.85 °C`, with identical SHA-256 outputs across Q4 (`d7990aa3478e925d`
    greedy, `b4bade1439b2c17f` sampled), Q8 (`011196ea49ecbc8b` greedy,
    `03e68f232e6d1e7b` sampled), and Disk Restore (`9aefc3cdb2889b4b`), and
    zero decode/prefill regression (Q8 AR `38.25`, MTP `72.88`, sampled
    `57.36`, C4 MTP `116.49`, Prefill `1750/1878/2055`; Q4 AR `42.25–42.81`,
    MTP `86.33–86.93`, sampled `60.03–60.08`, C4 MTP `126.71–131.10`, Prefill
    `1966–1983/2113–2114/2218–2224`).
  - On `misty`'s Kingston NVMe (`/opt`), reading aged Sep 25 data vs a fresh
    1 GiB `O_DIRECT` copy measured `349 MB/s` vs `5,173 MB/s` (1 thread) /
    `5,762 MB/s` (4 threads), confirming old-cell LDPC retry throttling;
    keeping rank 1 diskless during `mode=rank0_reads` avoids the slow
    `14.9 MB/s` (`99.85 °C`) sustained write cost of rewriting shards while
    eliminating the load bottleneck.

### Split sampled and batched MTP draft heads

When drafting with `candidates` (sampled requests) or across concurrent MTP
sessions (`MtpHeads`), both ranks previously projected the replicated full or
subset draft vocabulary head before selecting candidates.

- Added `Executor::SplitDefaultMtpHead` (`executor.cpp`, `executor_tp.cpp`) for
  single-request sampled drafting when returning `candidates` without
  `confidence`: each rank scores half of `draft_output()` / `output()` (with
  rank 0 also scoring `DraftTable`), runs `MtpTopCandidates`, remaps rank 0's
  draft-table rows, and merges both ranks' top-64 candidates across one
  `AllReduce(exchange, 1)` (`SplitMtpCandidatesPack` /
  `SplitMtpCandidatesMerge` in `kernels_tp.hip.cpp`).
- Added `Executor::SplitMtpHeads` (`batch.cpp`, `executor_tp.cpp`) for batched
  drafting across greedy, sampled, and mixed subset/full batches (`!any_confidence`),
  exchanging either packed argmax pairs (`SplitArgmaxBatchPart` /
  `SplitArgmaxBatchFinishIds`) or per-member top-64 candidates in one collective.
- Deferred verification `TwoRankGatherHalves` was evaluated separately and not
  retained: because `Rollback` downloads the accepted frontier row's full logits
  to `logits_` every speculative round, deferring the gather added per-round
  serial collectives and stream syncs (`Q8 C4 MTP` `−2.3%`).
- Verified with `mtp_ops_test` (`CheckSplitArgmaxBatch`, `CheckSplitMtpCandidates`),
  all 8 CI gates, bit-identical two-host probes (`tp_ar`, `tp_mtp`,
  `tp_batched --width 4`), and `bench_tp2.py all` against `0c964fe8`:
  Q8 MTP sampled `57.36 → 58.51 tok/s` (`+2.0%`, `sha256=03e68f232e6d1e7b`),
  Q8 MTP greedy `72.88 → 73.75` (`sha256=011196ea49ecbc8b`), Q8 AR `38.39`,
  Q8 C4 MTP `113.59`, Q8 Prefill `1751 / 1886 / 2058`, Q8 Disk Restore `48.11 s` /
  `138.9 ms` (`sha=9aefc3cdb2889b4b`); Q4 MTP sampled `60.08 → 60.21`
  (`sha256=b4bade1439b2c17f`), Q4 MTP greedy `86.30` (`sha256=d7990aa3478e925d`),
  Q4 C4 MTP `131.09`, Q4 AR `42.63`, Q4 Prefill `1982 / 2117 / 2226`.

### Rejected follow-ups (December 3, 2026)

- **BF16 wire compression for multi-row RDMA collectives (`Option 2`)**: tested
  symmetric `bf16(local) + bf16(peer)` reduction for `rows >= 4` (`TwoRankAllReduce`
  and 4-slot `TwoRankSplitReduce` via `StagePartialBf16`/`ConvertF32ToBf16`/
  `AddPeerBf16`). While `--allreduce-bench 200` improved `rows=512` (`753.8 →
  585.1 µs` p50 on rank 1) and fixing uncached `queued.send` reads recovered
  `rows=8` (`60.5 → 36.2–36.5 µs` vs `35.3 µs` FP32), `bench_tp2.py all` showed
  only `+0.4–1.1%` Q8 / `+0.7–1.7%` Q4 prefill (dual-trunk `TwoRankSplitReduce`
  already hides most wire time), broke `AR == MTP` SHA-256 parity across
  prompt prefill (`d7990aa3478e925d → 7946480745d7e023` Q4, `011196ea49ecbc8b →
  fa987db32188be1a` Q8), and shifted Q4 MTP greedy `86.30 → 78.06 tok/s` (`−9.5%`,
  `81 → 95` rounds) and Q8 C4 MTP `113.59 → 111.89` (`−1.5%`). Reverted cleanly.
- **Splitting `Q8_0` MTP draft block attention (`Option 4`)**: inspection showed
  `mtp.block` MoE (`ffn_*_exps`) and shared experts were already split under TP=2;
  only its `~53 MB` attention projections were replicated. Splitting MTP attention
  heads across ranks (`MtpAttentionFits` + `AllReduce(..., false)` after `attn_out`
  in `MtpBody`/`MtpStepBatch`) saved only `~0.09–0.11 GiB/GPU` while adding an
  all-reduce per draft step. On `bench_tp2.py all` (`tp_ar`/`tp_mtp` bit-identical
  to `f5bd5ead`), Q4 MTP greedy measured `88.52`, sampled `60.91`, C4 `128.51`
  (`−2.0%`), while Q8 regressed across MTP greedy (`73.75 → 61.88`, `−16.1%`),
  sampled (`58.51 → 50.75`, `−13.3%`), and C4 (`113.59 → 97.64`, `−14.0%`). Reverted
  cleanly back to `f5bd5ead`.
