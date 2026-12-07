/* Derived from Ramulator's latency-throughput frontend.
MIT License

Copyright (c) 2023 SAFARI Research Group at ETH Zurich and Carnegie Mellon University

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include <optional>
#include <stdexcept>
#include <vector>

#include "ramulator/base/param.h"
#include "ramulator/frontend/i_frontend.h"

namespace Ramulator {

class CalibratedDrainTrace : public IFrontEnd, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IFrontEnd, CalibratedDrainTrace, "CalibratedDrainTrace")

  int addr_vec_size, total_banks, row_pos, col_pos, rows, prefetch, columns, stream_columns;
  int num_requests, channels, tail_cycles, request_bytes;
  bool stagger_rows, read_only;
  std::vector<int> bank_positions, bank_counts;
  std::optional<Request> retry;
  int sent = 0, completed = 0;
  size_t tail_ticks = 0;

 public:
  void init() override {
    RAMULATOR_PARSE_PARAM(m_clock_ratio, unsigned int, "clock_ratio").required();
    RAMULATOR_PARSE_PARAM(addr_vec_size, int, "addr_vec_size").required();
    RAMULATOR_PARSE_PARAM(total_banks, int, "total_bank_units").required();
    RAMULATOR_PARSE_PARAM(row_pos, int, "row_pos").required();
    RAMULATOR_PARSE_PARAM(col_pos, int, "col_pos").required();
    RAMULATOR_PARSE_PARAM(rows, int, "num_rows").required();
    RAMULATOR_PARSE_PARAM(prefetch, int, "internal_prefetch_size").required();
    RAMULATOR_PARSE_PARAM(columns, int, "num_cls").required();
    RAMULATOR_PARSE_PARAM(stream_columns, int, "stream_cls").required();
    RAMULATOR_PARSE_PARAM(bank_positions, std::vector<int>, "bank_positions").required();
    RAMULATOR_PARSE_PARAM(bank_counts, std::vector<int>, "bank_counts").required();
    RAMULATOR_PARSE_PARAM(stagger_rows, bool, "stagger_stream_rows").required();
    RAMULATOR_PARSE_PARAM(num_requests, int, "num_streaming_requests").required();
    RAMULATOR_PARSE_PARAM(channels, int, "sweep_channels").required();
    RAMULATOR_PARSE_PARAM(tail_cycles, int, "sweep_tail_cycles").required();
    RAMULATOR_PARSE_PARAM(read_only, bool, "read_only").required();
    RAMULATOR_PARSE_PARAM(request_bytes, int, "request_bytes").required();
    if (num_requests <= 0 || channels <= 0 || stream_columns <= 0 || stream_columns > columns) {
      throw std::runtime_error("Invalid drain trace configuration");
    }
    m_stats.add("streaming_requests_sent", sent);
    m_stats.add("stream_latency_samples_completed", completed);
  }

  int get_num_cores() override { return 2; }

  void tick() override {
    ++m_clk;
    for (int slot = 0; slot < channels && sent < num_requests; ++slot) {
      if (!retry) {
        retry = make_request(sent);
      }
      if (m_memory_system->send(*retry)) {
        ++sent;
        retry.reset();
      }
    }
  }

  bool is_finished() override {
    if (sent < num_requests || completed < num_requests) {
      return false;
    }
    return tail_ticks++ >= static_cast<size_t>(tail_cycles) * get_clock_ratio();
  }

 private:
  Request make_request(size_t idx) {
    AddrVec_t av(addr_vec_size, 0);
    av[0] = idx % channels;
    idx /= channels;
    int flat_bank = idx % total_banks;
    size_t bank_index = idx / total_banks;
    if (stagger_rows) {
      if (total_banks <= stream_columns) {
        bank_index += static_cast<size_t>(flat_bank) * stream_columns / total_banks;
      } else {
        size_t banks_per_phase = (static_cast<size_t>(total_banks) + stream_columns - 1) / stream_columns;
        bank_index += (static_cast<size_t>(flat_bank) / banks_per_phase) % stream_columns;
      }
    }
    int column = bank_index % stream_columns;
    int row = (bank_index / stream_columns) % rows;
    av[row_pos] = row;
    av[col_pos] = column * prefetch;
    int bank = flat_bank;
    for (int i = static_cast<int>(bank_positions.size()) - 1; i >= 0; --i) {
      av[bank_positions[i]] = bank % bank_counts[i];
      bank /= bank_counts[i];
    }

    Request req(av, read_only ? Request::Type::Read : Request::Type::Write);
    req.addr = (static_cast<Addr_t>(flat_bank) * rows + row) * columns + column;
    req.source_id = 0;
    req.size_bytes = m_memory_system->get_tx_bytes();
    if (req.size_bytes != request_bytes) {
      throw std::runtime_error("HBM transaction width does not match the requested width");
    }
    req.callback = [this](Request&) { ++completed; };
    return req;
  }
};

}  // namespace Ramulator
