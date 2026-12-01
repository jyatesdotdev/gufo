#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <utility>

#include "src/models/qwen38_flash_next/kernels/rocm/communicator.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/executor.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/executor_detail.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen38_flash_next::rocm {
namespace {

using core::GgmlType;
using detail::AssignError;
using detail::Check;
using detail::InjectWeights;
using detail::PrefillPhase;
using detail::SmallType;
using detail::WidePrefill;

}  // namespace

std::function<bool(float*, std::size_t, hipStream_t, std::string*)>
Executor::TwoRankAllReduce(std::shared_ptr<Communicator> communicator,
                           std::uint32_t hidden) {
  return [communicator = std::move(communicator), hidden](
             float* data, std::size_t bytes, hipStream_t stream,
             std::string* error) {
    Communicator::QueuedPartial queued;
    if (!communicator->QueuePartial(bytes, &queued, error)) {
      return false;
    }
    StagePartial(data, queued.send, bytes / sizeof(float), queued.arrivals,
                 queued.ready, queued.value, stream);
    WaitValue(queued.arrived, queued.value, queued.wait_ticks, queued.timed_out,
              stream);
    const std::size_t rows = bytes / (sizeof(float) * hidden);
    if (rows != 0) {
      AddRowsBroadcast(queued.peer, data, static_cast<std::uint32_t>(rows),
                       hidden, 1, stream);
    }
    return true;
  };
}

std::function<bool(std::string*)> Executor::TwoRankReduceStatus(
    std::shared_ptr<Communicator> communicator) {
  return [communicator = std::move(communicator)](std::string* error) {
    return communicator->CheckQueued(error);
  };
}

Executor::SplitReduce Executor::TwoRankSplitReduce(
    std::shared_ptr<Communicator> communicator, std::uint32_t hidden) {
  SplitReduce reduce;
  reduce.start = [communicator](const float* data, std::size_t bytes,
                                hipStream_t stream, std::string* error) {
    return communicator->StartPartial(data, bytes, stream, error);
  };
  reduce.finish = [communicator = std::move(communicator), hidden](
                      float* data, std::size_t bytes, hipStream_t stream,
                      std::string* error) {
    const float* peer = communicator->FinishPartial(bytes, error);
    if (peer == nullptr) {
      return false;
    }
    const std::size_t rows = bytes / (sizeof(float) * hidden);
    if (rows != 0) {
      AddRowsBroadcast(peer, data, static_cast<std::uint32_t>(rows), hidden, 1,
                       stream);
    }
    return true;
  };
  return reduce;
}

std::function<bool(float*, std::uint32_t, std::uint32_t, hipStream_t,
                   std::string*)>
Executor::TwoRankGatherHalves(std::shared_ptr<Communicator> communicator,
                              std::uint32_t rank) {
  return [communicator = std::move(communicator), rank](
             float* data, std::uint32_t rows, std::uint32_t half,
             hipStream_t stream, std::string* error) {
    const std::size_t count = std::size_t{rows} * half;
    const std::size_t bytes = count * sizeof(float);
    Communicator::QueuedPartial queued;
    if (!communicator->QueuePartial(bytes, &queued, error)) {
      return false;
    }
    StagePartial(data, queued.send, count, queued.arrivals, queued.ready,
                 queued.value, stream);
    WaitValue(queued.arrived, queued.value, queued.wait_ticks, queued.timed_out,
              stream);
    AssembleSplitLogits(queued.send, queued.peer, data, rows, half, rank,
                        stream);
    return true;
  };
}

bool Executor::ScoreOutput(const float* x, float* dst, std::uint32_t rows,
                           bool batch, std::string* error_msg) const {
  const DeviceTensor& output = model_->output();
  if (rows == 0 || model_->tp_world_size() != 2 || !options_.gather_halves ||
      output.format_state != nullptr || output.type != GgmlType::kQ8_0 ||
      output.cols % 32 != 0 || output.rows % 2 != 0) {
    return batch ? DenseBatch(output, x, dst, rows, error_msg)
                 : Dense(output, x, dst, rows, error_msg);
  }
  const std::uint32_t half = output.rows / 2;
  const std::size_t half_bytes = std::size_t{half} * sizeof(float);
  if (options_.max_exchange_bytes < half_bytes) {
    return batch ? DenseBatch(output, x, dst, rows, error_msg)
                 : Dense(output, x, dst, rows, error_msg);
  }
  const std::uint32_t max_chunk = static_cast<std::uint32_t>(
      std::min<std::size_t>(rows, options_.max_exchange_bytes / half_bytes));
  const std::uint32_t rank = model_->tp_rank();
  DeviceTensor part = output;
  part.rows = half;
  part.data = static_cast<std::uint8_t*>(output.data) +
              std::size_t{rank} * half * (output.cols / 32) * 34;
  for (std::uint32_t off = 0; off < rows;) {
    const std::uint32_t chunk = std::min(rows - off, max_chunk);
    const float* x_chunk = x + std::size_t{off} * output.cols;
    float* dst_chunk = dst + std::size_t{off} * output.rows;
    const bool dense_ok =
        batch ? DenseBatch(part, x_chunk, dst_chunk, chunk, error_msg)
              : Dense(part, x_chunk, dst_chunk, chunk, error_msg);
    if (!dense_ok || !options_.gather_halves(dst_chunk, chunk, half, stream_,
                                             error_msg)) {
      return false;
    }
    off += chunk;
  }
  return true;
}

bool Executor::AllReduce(float* data, std::size_t rows, std::string* error_msg,
                         bool observe) const {
  if (model_->tp_world_size() == 1) {
    return true;
  }
  const std::size_t hidden = config().hidden_size;
  if (rows > std::numeric_limits<std::size_t>::max() / hidden ||
      rows * hidden > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    if (error_msg != nullptr) {
      *error_msg = "Flash-Next all-reduce byte count overflows";
    }
    return false;
  }
  const std::size_t bytes = rows * hidden * sizeof(float);
  if (!options_.all_reduce ||
      !options_.all_reduce(data, bytes, stream_, error_msg)) {
    if (error_msg != nullptr && error_msg->empty()) {
      *error_msg = "Flash-Next all-reduce failed";
    }
    return false;
  }
  if (observe && options_.moe_observer) {
    options_.moe_observer(data, bytes, stream_);
  }
  return true;
}

Executor::Scratch Executor::PairScratch(const Scratch& base) const {
  auto s = base;
  s.res = pair_res_;
  s.block_out = pair_block_out_;
  s.inject = pair_inject_;
  if (config().ple_layer >= 0) {
    s.ple_value = s.block_out;
  }
  if (has_mtp()) {
    s.mtp_res = s.res;
  }
  return s;
}

bool Executor::ForwardPair(Session& session,
                           std::span<const std::int32_t> tokens,
                           std::uint32_t lead, std::uint32_t n_logits,
                           float* logits, std::string* error_msg) const {
  // Forward validated the chunk, bumped the mutation epoch, staged the tokens
  // and the first batch's control, and started the n-gram fetch for both
  // batches. What follows computes what two Forward calls of `lead` rows and
  // the rest compute, with the draft block's catch-up between them.
  // Each batch runs every kernel the same way; only their order changes:
  //
  //   A0 B0 | A1 B1 | ... where Ai is batch A's layer i up to its MoE partial,
  //   then the sum of that partial and the layer's final combine.
  //
  // A's partial crosses the link while B computes the same layer, and B's
  // while A computes the next one. B's layer reads A's state of that layer
  // (KV rows, recurrent state, pooled blocks), which A has written by then.
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  const std::uint32_t n_a = lead;
  const std::uint32_t n_b = n - n_a;
  const std::uint32_t start_a = session.position_;
  const std::uint32_t start_b = start_a + n_a;
  const auto sparse_at = [&](std::uint32_t start, std::uint32_t rows) {
    return c.compress_ratio > 0 && start + rows > c.indexer_top_k;
  };
  const auto complete_at = [&](std::uint32_t start, std::uint32_t rows) {
    return c.compress_ratio > 0 ? (start + rows) / c.compress_ratio : 0;
  };
  const bool sparse_a = sparse_at(start_a, n_a);
  const bool sparse_b = sparse_at(start_b, n_b);
  const std::uint32_t complete_a = complete_at(start_a, n_a);
  const std::uint32_t complete_b = complete_at(start_b, n_b);
  const std::uint32_t blocks_a = session.blocks_;
  const std::uint32_t blocks_b = sparse_a ? complete_a : blocks_a;
  control_host_[1] = control_host_[0];
  control_host_[1].position = start_b;
  control_host_[1].blocks = blocks_b;

  // Each lane runs its layers as parts: a split layer's GDN or attention
  // block, then the rest of the layer to its MoE output. A part that ends in
  // a partial starts its sum and yields to the other lane.
  struct Lane {
    Scratch scratch;
    TrunkBatch batch;
    const std::int32_t* tokens;
    bool normed;
    std::uint32_t inject_parts;
    std::uint32_t part;  ///< the next part to run
    bool pending;        ///< its last part's sum is in flight
  };
  const Scratch base = s_;
  std::array<Lane, 2> lanes{
      Lane{.scratch = base,
           .batch = {.n = n_a,
                     .start_pos = start_a,
                     .pool_grid = sparse_a && complete_a > blocks_a
                                      ? complete_a - blocks_a
                                      : 0,
                     .sparse = sparse_a,
                     .speculative = false,
                     .control = session.control_,
                     .emb_row = 0},
           .tokens = s_.tokens,
           .normed = false,
           .inject_parts = inject_parts_,
           .part = 0,
           .pending = false},
      Lane{.scratch = PairScratch(base),
           .batch = {.n = n_b,
                     .start_pos = start_b,
                     .pool_grid = sparse_b && complete_b > blocks_b
                                      ? complete_b - blocks_b
                                      : 0,
                     .sparse = sparse_b,
                     .speculative = false,
                     .control = pair_control_,
                     .emb_row = n_a},
           .tokens = s_.tokens + n_a,
           .normed = false,
           .inject_parts = inject_parts_,
           .part = 0,
           .pending = false}};
  // Sums finish in the order they started. A failed forward still waits for
  // the exchanges it started, so both ranks' sequences stay aligned.
  std::array<const Lane*, 2> in_flight{};
  std::size_t flying = 0;
  struct Settle {
    const Executor* executor;
    const Scratch& base;
    std::array<const Lane*, 2>& in_flight;
    std::size_t& flying;
    ~Settle() {
      const auto& reduce = executor->options_.split_reduce;
      for (std::size_t i = 0; i < flying; ++i) {
        const Lane& lane = *in_flight[i];
        std::string ignored;
        (void)reduce.finish(lane.scratch.block_out,
                            static_cast<std::size_t>(lane.batch.n) *
                                executor->config().hidden_size * sizeof(float),
                            executor->stream_, &ignored);
      }
      executor->UseScratch(base);
    }
  } settle{this, base, in_flight, flying};
  const auto bytes = [&](const Lane& lane) {
    return static_cast<std::size_t>(lane.batch.n) * c.hidden_size *
           sizeof(float);
  };
  const auto enter = [&](const Lane& lane) {
    UseScratch(lane.scratch);
    inject_parts_ = lane.inject_parts;
  };
  const std::uint32_t parts = 2 * c.num_layers;
  // Runs the lane's parts until one ends in a partial, whose sum it starts.
  const auto advance = [&](Lane& lane) {
    while (lane.part < parts) {
      const std::uint32_t part = lane.part++;
      const std::uint32_t il = part / 2;
      if (part % 2 == 0) {
        if (!session.CheckCancellation(error_msg) ||
            !MixerPart(session, il, lane.batch, lane.normed, false,
                       error_msg)) {
          return false;
        }
        if (!model_->layers()[il].mixer_split) {
          continue;
        }
      } else if (!MoePart(il, lane.batch.n, false, error_msg)) {
        return false;
      }
      if (!options_.split_reduce.start(s_.block_out, bytes(lane), stream_,
                                       error_msg)) {
        return false;
      }
      in_flight[flying++] = &lane;
      lane.inject_parts = inject_parts_;
      lane.pending = true;
      return true;
    }
    return true;
  };
  // Adds the peer's partial of the lane's last part; after a MoE output, the
  // layer's final combine follows.
  const auto finish = [&](Lane& lane) {
    if (flying == 0 || in_flight[0] != &lane) {
      AssignError(error_msg, "prefill pair sums finished out of order");
      return false;
    }
    in_flight[0] = in_flight[1];
    --flying;
    lane.pending = false;
    if (!options_.split_reduce.finish(s_.block_out, bytes(lane), stream_,
                                      error_msg)) {
      return false;
    }
    const std::uint32_t part = lane.part - 1;
    if (part % 2 == 1) {
      if (options_.moe_observer) {
        options_.moe_observer(s_.block_out, bytes(lane), stream_);
      }
      lane.normed = LayerBack(part / 2, lane.batch.n);
    }
    return true;
  };

  if (!Check(hipMemcpyAsync(session.control_, &control_host_[0],
                            sizeof(Session::Control), hipMemcpyHostToDevice,
                            stream_),
             "control upload", error_msg) ||
      !Check(hipMemcpyAsync(pair_control_, &control_host_[1],
                            sizeof(Session::Control), hipMemcpyHostToDevice,
                            stream_),
             "control upload", error_msg) ||
      !Check(hipMemcpyAsync(s_.tokens, tokens_host_, n * sizeof(std::int32_t),
                            hipMemcpyHostToDevice, stream_),
             "token upload", error_msg)) {
    return false;
  }
  for (Lane& lane : lanes) {
    enter(lane);
    EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
                lane.tokens, s_.res, lane.batch.n, c.hidden_size, c.hc_count,
                stream_);
    session.vision_input_.Inject(s_.res, lane.batch.start_pos, lane.batch.n,
                                 c.hidden_size, c.hc_count, stream_);
    if (!advance(lane)) {
      return false;
    }
  }
  while (lanes[0].pending || lanes[1].pending) {
    for (Lane& lane : lanes) {
      if (!lane.pending) {
        continue;
      }
      enter(lane);
      if (!finish(lane) || !advance(lane)) {
        return false;
      }
    }
  }

  // Batch B's logits, as its own Forward would compute them.
  const std::size_t hc_dim = c.HcDim();
  if (n_logits > 0) {
    PrefillPhase head_phase(false);
    enter(lanes[1]);
    const std::size_t skip = static_cast<std::size_t>(n_b - n_logits);
    if (!HcMix(model_->hc_head(), s_.res + skip * hc_dim, false, s_.mixed,
               nullptr, n_logits, error_msg) ||
        !ScoreOutput(s_.mixed, s_.logits, n_logits, false, error_msg) ||
        (logits != nullptr &&
         !Check(hipMemcpyAsync(logits_host_, s_.logits,
                               static_cast<std::size_t>(n_logits) *
                                   c.vocab_size * sizeof(float),
                               hipMemcpyDeviceToHost, stream_),
                "logits download", error_msg))) {
      return false;
    }
  }
  // The draft block keeps each batch's final rows in turn: A's for the
  // step that bridges the two batches, then B's.
  const auto keep = [&](const Lane& lane) {
    const std::uint32_t kept = std::min(lane.batch.n, options_.max_speculative);
    return Check(hipMemcpyAsync(
                     session.mtp_.target_hidden,
                     lane.scratch.res +
                         static_cast<std::size_t>(lane.batch.n - kept) * hc_dim,
                     static_cast<std::size_t>(kept) * hc_dim * sizeof(float),
                     hipMemcpyDeviceToDevice, stream_),
                 "hidden keep", error_msg);
  };
  if ((session.mtp_enabled_ && !keep(lanes[0])) ||
      !Drain("forward", error_msg)) {
    return false;
  }
  session.position_ = start_b;
  if (sparse_a) {
    session.blocks_ = complete_a;
  }
  if (session.mtp_enabled_) {
    // Catch up over A (hidden rows from A's residual), bridge to B's first
    // token from A's kept final row, keep B's rows, then catch up over B.
    PrefillPhase draft_phase(false);
    enter(lanes[0]);
    const std::uint32_t kept_a = std::min(n_a, options_.max_speculative);
    if (!MtpForward(session, tokens.subspan(1, n_a - 1), 0, {.kv_only = true},
                    error_msg, s_.res) ||
        !MtpForward(session, tokens.subspan(n_a, 1),
                    static_cast<std::int32_t>(kept_a - 1), {}, error_msg) ||
        !keep(lanes[1])) {
      return false;
    }
  }
  ++session.mutation_epoch_;
  session.spec_base_ = start_b;
  session.position_ = start_b + n_b;
  if (sparse_b) {
    session.blocks_ = complete_b;
  }
  if (session.mtp_enabled_ && n_b > 1) {
    PrefillPhase draft_phase(false);
    enter(lanes[1]);
    if (!MtpForward(session, tokens.subspan(n_a + 1), 0, {.kv_only = true},
                    error_msg, s_.res)) {
      return false;
    }
  }
  if (n_logits > 0 && logits != nullptr) {
    // The last MtpForward (or the forward itself) synchronized the stream.
    std::copy_n(logits_host_, static_cast<std::size_t>(n_logits) * c.vocab_size,
                logits);
  }
  return true;
}

bool Executor::MixerPart(Session& session, std::uint32_t il,
                         const TrunkBatch& batch, bool normed, bool reduce,
                         std::string* error_msg, bool last_only) const {
  const Config& c = config();
  const DeviceLayer& l = model_->layers()[il];
  const std::uint32_t n = batch.n;
  if (c.IsPleLayer(il) && !Ple(l, session, n, s_.res, batch.speculative,
                               error_msg, false, {}, batch.emb_row)) {
    return false;
  }
  // The rank's stacked SSM projections share the F16 mix, just as in the
  // single-host path. Neither consumes its F32 or tiled Q8 copies.
  const bool half_only = WidePrefill(n) && n <= options_.max_batch &&
                         l.linear && DenseF16Route(l.ssm_in, n) &&
                         l.ssm_alpha_beta.type == GgmlType::kF16 &&
                         l.ssm_alpha_beta.cols == l.ssm_in.cols;
  mix_next_ = l.linear ? &l.ssm_in : &l.attn_qkv;
  const bool mixed_ok = HcMix(l.hc_attn, s_.res, normed, s_.mixed, s_.inject, n,
                              error_msg, half_only);
  mix_next_ = nullptr;
  if (!mixed_ok) {
    return false;
  }
  if (l.linear) {
    if (!LinearAttention(l, session.linear_[il], s_.mixed, s_.block_out, n,
                         batch.speculative, error_msg, false, true)) {
      return false;
    }
  } else if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out, n,
                        &batch.control->position, &batch.control->blocks,
                        batch.start_pos, batch.pool_grid, session.max_context_,
                        batch.sparse, error_msg, last_only, false, true)) {
    return false;
  }
  return !reduce || !l.mixer_split ||
         AllReduce(s_.block_out, n, error_msg, false);
}

bool Executor::MoePart(std::uint32_t il, std::uint32_t n_tokens, bool reduce,
                       std::string* error_msg) const {
  const DeviceLayer& l = model_->layers()[il];
  // Each combine also norms the residual for the mixer that follows it,
  // unless PLE rewrites the residual first.
  // A decode batch's combine joins the mixer's launch that follows it.
  Combine(s_.res, l.hc_ffn.norm.f32(), n_tokens, InjectWeights(l.hc_ffn),
          &l.hc_ffn);
  mix_next_ = &l.router;
  const bool mixed_ok =
      HcMix(l.hc_ffn, s_.res, true, s_.mixed, s_.inject, n_tokens, error_msg);
  mix_next_ = nullptr;
  // Keep moe_defer_ok_ false under TP: AllReduce needs materialized block_out.
  return mixed_ok &&
         Moe(l, s_.mixed, s_.block_out, n_tokens, error_msg, false, reduce);
}

bool Executor::LayerBack(std::uint32_t il, std::uint32_t n_tokens) const {
  const Config& c = config();
  const auto& layers = model_->layers();
  const float* next_norm =
      il + 1 < c.num_layers
          ? (c.IsPleLayer(il + 1) ? nullptr : layers[il + 1].hc_attn.norm.f32())
          : nullptr;  // the head norms the rows it reads itself
  const DeviceMixer* next_mixer =
      il + 1 < c.num_layers ? &layers[il + 1].hc_attn : nullptr;
  Combine(s_.res, next_norm, n_tokens,
          next_norm ? InjectWeights(*next_mixer) : nullptr, next_mixer);
  return next_norm != nullptr;
}

}  // namespace gufo::models::qwen38_flash_next::rocm
