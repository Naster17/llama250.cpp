#include "server-slot-sched.h"

#include "common.h"
#include "file-lock.h"
#include "hash/hash.h"
#include "llama.h"
#include "log.h"
#include "../../src/llama-ext.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <regex>

#if !defined(_WIN32)
#include <unistd.h>
#endif

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache_disk
//

namespace fs = std::filesystem;

static const char * FILE_EXT     = ".cache";
static const char * FILE_EXT_TMP = ".tmp";

// of any compat id, other files in the directory are left alone
static const std::regex re_file_name("[0-9a-f]{16}-[0-9a-f]{32}\\.cache");
static const std::regex re_file_name_tmp("[0-9a-f]{16}-[0-9a-f]{32}\\.cache\\.tmp");

struct server_cache_disk_header {
    uint32_t magic   = 0x48434143; // "CACH"
    uint32_t version = 2; // to be increased when the file format changes

    uint64_t n_tokens      = 0;
    uint64_t n_checkpoints = 0;

    // in bytes
    uint64_t size_tokens      = 0; // server_tokens::serialize()
    uint64_t size_main        = 0;
    uint64_t size_drft        = 0;
    uint64_t size_checkpoints = 0; // headers included
};
static_assert(sizeof(server_cache_disk_header) == 56, "unexpected header size");

struct server_cache_disk_checkpoint {
    int64_t n_tokens = 0;
    int32_t pos_min  = 0;
    int32_t pos_max  = 0;

    // in bytes
    uint64_t size_tgt  = 0;
    uint64_t size_dft  = 0;
    uint64_t size_spec = 0;
};
static_assert(sizeof(server_cache_disk_checkpoint) == 40, "unexpected checkpoint header size");

// full prompt states can be several GiB: bound both lost work and write amplification
static constexpr size_t CACHE_DISK_SAVE_MIN_STEP_TOKENS = 8192;
static constexpr size_t CACHE_DISK_SAVE_MAX_AUTO_STEP_TOKENS = 32768;

static std::string make_name(const std::string & compat, const server_tokens::prompt_hash & hash) {
    static const char hex[] = "0123456789abcdef";

    // half of the hash is enough for a file name
    std::string res = compat + "-";
    for (size_t i = 0; i < hash.size() / 2; i++) {
        res += hex[hash[i] >> 4];
        res += hex[hash[i] & 0xf];
    }
    return res + FILE_EXT;
}

static void read_bytes(std::ifstream & in, void * data, size_t size) {
    in.read((char *) data, size);
    if (in.bad() || !in.is_open()) {
        throw std::ios_base::failure("cannot read cache file");
    }
    if (!in.good()) {
        throw std::runtime_error("unexpected end of file");
    }
}

static void consume_bytes(uint64_t & remaining, uint64_t size) {
    if (size > remaining) {
        throw std::runtime_error("invalid cache file size");
    }
    remaining -= size;
}

static void write_bytes(std::ofstream & out, const void * data, size_t size) {
    out.write((const char *) data, size);
}

// append bytes to an existing file and advance the expected offset
static bool append_file_bytes(const fs::path & path, const void * data, size_t size, uint64_t & offset) {
    if (size == 0) {
        return true;
    }
    std::ofstream out(path, std::ios::binary | std::ios::app);
    if (!out) {
        return false;
    }
    out.write((const char *) data, (std::streamsize) size);
    out.close();
    if (!out.good()) {
        return false;
    }
    offset += size;
    return true;
}

static double mib_per_second(size_t bytes, int64_t t_us) {
    if (t_us <= 0) {
        return 0.0;
    }
    return (double) bytes / (1024.0 * 1024.0) / ((double) t_us / 1000000.0);
}

// reads the header and the tokens, the stream is left at the start of the state
static server_cache_disk_header read_header(std::ifstream & in, const std::string & compat, bool has_mtmd, server_prompt_cache_disk_entry & entry) {
    server_cache_disk_header header;
    read_bytes(in, &header, sizeof(header));

    if (header.magic != server_cache_disk_header().magic || header.version != server_cache_disk_header().version) {
        throw std::runtime_error("unsupported file version");
    }

    uint64_t remaining = entry.size;
    consume_bytes(remaining, sizeof(header));
    consume_bytes(remaining, header.size_tokens);
    consume_bytes(remaining, header.size_main);
    consume_bytes(remaining, header.size_drft);
    if (header.size_tokens % sizeof(llama_token) != 0 || header.size_checkpoints != remaining ||
            header.n_checkpoints > remaining / sizeof(server_cache_disk_checkpoint)) {
        throw std::runtime_error("invalid header");
    }

    llama_tokens tokens_data(header.size_tokens / sizeof(llama_token));
    read_bytes(in, tokens_data.data(), header.size_tokens);

    entry.tokens = server_tokens::deserialize(tokens_data, has_mtmd);

    if (entry.tokens.size() != header.n_tokens || make_name(compat, entry.tokens.get_hash()) != entry.name) {
        throw std::runtime_error("the tokens do not match the file name");
    }

    return header;
}

server_prompt_cache_disk::server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd)
        : dir(dir), compat(compat), limit_size(limit_size), has_mtmd(has_mtmd), lock_path((this->dir / ".lock").string()) {
    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return;
    }
    refresh();

    const size_t n_usable = std::count_if(entries.begin(), entries.end(), [](const auto & entry) {
        return !entry.tokens.empty();
    });

    SRV_INF("disk prompt cache '%s': %zu prompts, %zu other files, %.3f MiB (limit: %.3f MiB)\n",
            this->dir.string().c_str(), n_usable, entries.size() - n_usable, size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
}

void server_prompt_cache_disk::refresh() {
    entry_list known = std::move(entries);
    entries.clear();

    std::error_code ec;
    for (const auto & file : fs::directory_iterator(dir, ec)) {
        if (!file.is_regular_file(ec)) {
            continue;
        }

        const std::string name = file.path().filename().string();

        // a file is written under the lock, so this one was left by a server that was killed
        if (std::regex_match(name, re_file_name_tmp)) {
            const auto size_file = file.file_size(ec);
            if (!ec) {
                SRV_INF("removing stale temporary disk cache file '%s' (%.3f MiB)\n",
                        file.path().string().c_str(), size_file / (1024.0 * 1024.0));
            } else {
                SRV_INF("removing stale temporary disk cache file '%s'\n", file.path().string().c_str());
                ec.clear();
            }
            fs::remove(file.path(), ec);
            continue;
        }

        if (!std::regex_match(name, re_file_name)) {
            continue;
        }

        const auto size_file = file.file_size(ec);
        if (ec || size_file > SIZE_MAX) {
            continue;
        }

        server_prompt_cache_disk_entry entry;
        entry.name   = name;
        entry.size   = size_file;
        entry.t_used = file.last_write_time(ec);

        if (string_starts_with(name, compat + "-")) {
            const auto it = std::find_if(known.begin(), known.end(), [&entry](const auto & cur) {
                return cur.name == entry.name && cur.size == entry.size;
            });

            if (it != known.end() && !it->tokens.empty()) {
                // the header of a known file is not read again
                entry.tokens = std::move(it->tokens);
                known.erase(it);
            } else {
                try {
                    std::ifstream in(file.path(), std::ios::binary);
                    read_header(in, compat, has_mtmd, entry);
                } catch (const std::ios_base::failure & e) {
                    SRV_WRN("skipping '%s': %s\n", name.c_str(), e.what());
                } catch (const std::bad_alloc & e) {
                    SRV_ERR("failed to allocate memory for '%s': %s\n", name.c_str(), e.what());
                    entry.tokens.clear();
                } catch (const std::exception & e) {
                    SRV_WRN("removing '%s': %s\n", name.c_str(), e.what());
                    fs::remove(file.path(), ec);
                    continue;
                }
            }
        }

        entries.push_back(std::move(entry));
    }

    entries.sort([](const auto & a, const auto & b) {
        return a.t_used < b.t_used;
    });
    dir_mtime = fs::last_write_time(dir, ec);
}

size_t server_prompt_cache_disk::size() const {
    size_t res = 0;

    for (const auto & entry : entries) {
        res += entry.size;
    }

    return res;
}

server_prompt_cache_disk_stats server_prompt_cache_disk::get_stats() const {
    server_prompt_cache_disk_stats res = stats;
    res.n_files = entries.size();
    res.size    = size();
    return res;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::remove(entry_list::iterator it) {
    const fs::path path = dir / it->name;
    const size_t size_file = it->size;
    std::error_code ec;
    const bool removed = fs::remove(path, ec);
    if (ec) {
        SRV_WRN("failed to remove disk cache file '%s': %s\n", path.string().c_str(), ec.message().c_str());
    } else if (removed) {
        SRV_INF("removed disk cache file '%s' (%.3f MiB)\n", path.string().c_str(), size_file / (1024.0 * 1024.0));
    }

    return entries.erase(it);
}

void server_prompt_cache_disk::touch(entry_list::iterator it) {
    std::error_code ec;
    it->t_used = fs::file_time_type::clock::now();
    fs::last_write_time(dir / it->name, it->t_used, ec);

    entries.splice(entries.end(), entries, it);
}

// tool calls can put the last user message several tasks back
static std::vector<std::shared_ptr<const common_prompt_checkpoint>> select_checkpoints(const server_prompt & prompt) {
    std::vector<std::shared_ptr<const common_prompt_checkpoint>> res;
    if (prompt.checkpoints.empty()) {
        return res;
    }

    // not created by a task, e.g. loaded from a file: nothing is known about them
    const int id_task = prompt.checkpoints.back()->id_task;
    if (id_task == -1) {
        return { prompt.checkpoints.begin(), prompt.checkpoints.end() };
    }

    const common_prompt_checkpoint * ckpt_system = nullptr;
    const common_prompt_checkpoint * ckpt_user   = nullptr;
    for (const auto & ckpt : prompt.checkpoints) {
        if (ckpt->n_tokens <= prompt.n_system) {
            ckpt_system = ckpt.get();
        }
        if (ckpt->n_tokens <= prompt.last_user_pos) {
            ckpt_user = ckpt.get();
        }
    }

    for (const auto & ckpt : prompt.checkpoints) {
        if (ckpt->id_task == id_task || ckpt.get() == ckpt_system || ckpt.get() == ckpt_user) {
            res.push_back(ckpt);
        }
    }

    return res;
}

bool server_prompt_cache_disk::skip_save(const server_tokens & tokens, const std::string & name, bool force, bool * skipped, bool * covered) {
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->name == name) {
            SRV_INF(" - prompt is already on disk, '%s' (%.3f MiB)\n", (dir / name).string().c_str(), it->size / (1024.0 * 1024.0));
            if (skipped) {
                *skipped = true;
            }
            if (covered) {
                *covered = true;
            }
            touch(it);
            return true;
        }
    }

    // a longer saved prompt with this prompt as a prefix can restore the same tokens without writing
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        const size_t n_cur = it->tokens.size();
        if (n_cur < tokens.size()) {
            continue;
        }
        if (tokens.get_common_prefix(it->tokens) == tokens.size()) {
            stats.n_skips_covered++;
            if (skipped) {
                *skipped = true;
            }
            if (covered) {
                *covered = true;
            }
            SRV_TRC(" - prompt is covered by saved prompt '%s' (%zu >= %zu tokens), skipping\n",
                    it->name.c_str(), n_cur, tokens.size());
            touch(it);
            return true;
        }
    }

    if (force) {
        return false;
    }

    size_t best_prefix = 0;
    for (const auto & entry : entries) {
        const size_t n_cur = entry.tokens.size();
        if (n_cur == 0 || n_cur > tokens.size()) {
            continue;
        }
        if (tokens.get_common_prefix(entry.tokens) == n_cur) {
            best_prefix = std::max(best_prefix, n_cur);
        }
    }
    const size_t step = save_step(tokens.size());
    if (tokens.size() - best_prefix < step) {
        stats.n_skips_step++;
        if (skipped) {
            *skipped = true;
        }
        SRV_TRC(" - prompt on disk is recent enough, '%s' (saved %zu, new %zu tokens, step %zu), skipping\n",
                dir.string().c_str(), best_prefix, tokens.size(), step);
        return true;
    }

    return false;
}

bool server_prompt_cache_disk::save(const server_prompt_cache_state & state, bool force, bool * skipped, bool * covered) {
    if (skipped) {
        *skipped = false;
    }
    if (covered) {
        *covered = false;
    }
    const auto & tokens = state.prompt.tokens;

    if (tokens.empty() || state.data.main.empty()) {
        return false;
    }
    if (!are_lora_equal(state.prompt.lora, lora)) {
        stats.n_skips_lora++;
        return false;
    }
    if (tokens.size() < (size_t) min_tokens) {
        stats.n_skips_min_tokens++;
        return false;
    }

    const std::string name = make_name(compat, tokens.get_hash());

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    if (skip_save(tokens, name, force, skipped, covered)) {
        return true;
    }

    const auto checkpoints = select_checkpoints(state.prompt);

    std::vector<char> tokens_data;
    try {
        tokens_data = tokens.serialize();
    } catch (const std::exception & e) {
        SRV_WRN("failed to serialize the prompt: %s\n", e.what());
        return false;
    }

    server_cache_disk_header header;
    header.n_tokens      = tokens.size();
    header.n_checkpoints = checkpoints.size();
    header.size_tokens   = tokens_data.size();
    header.size_main     = state.data.main.size();
    header.size_drft     = state.data.drft.size();

    for (const auto & ckpt : checkpoints) {
        header.size_checkpoints += sizeof(server_cache_disk_checkpoint) + ckpt->tgt_size() + ckpt->dft_size() + ckpt->data_spec.size();
    }

    const size_t size_file = sizeof(header) + header.size_tokens + header.size_main + header.size_drft + header.size_checkpoints;

    if (limit_size > 0 && size_file > limit_size) {
        stats.n_skips_quota++;
        SRV_WRN(" - prompt size %.3f MiB exceeds disk cache size limit %.3f MiB, skipping\n",
                size_file / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return false;
    }

    const int64_t t_start = ggml_time_us();

    const fs::path path     = dir / name;
    const fs::path path_tmp = dir / (name + FILE_EXT_TMP);

    SRV_INF("writing prompt to disk, '%s' (n_tokens = %zu, %.3f MiB: target %.3f, draft %.3f, checkpoints %.3f, %zu checkpoint(s))\n",
            path_tmp.string().c_str(), tokens.size(), size_file / (1024.0 * 1024.0),
            header.size_main / (1024.0 * 1024.0), header.size_drft / (1024.0 * 1024.0),
            header.size_checkpoints / (1024.0 * 1024.0), checkpoints.size());

    std::error_code ec;
    {
        std::ofstream out(path_tmp, std::ios::binary | std::ios::trunc);

        write_bytes(out, &header, sizeof(header));
        write_bytes(out, tokens_data.data(), tokens_data.size());
        write_bytes(out, state.data.main.data(), state.data.main.size());
        write_bytes(out, state.data.drft.data(), state.data.drft.size());

        out.close();
        if (!out.good()) {
            SRV_ERR("failed to write '%s'\n", path_tmp.string().c_str());
            fs::remove(path_tmp, ec);
            return false;
        }
    }

    uint64_t offset = sizeof(header) + header.size_tokens + header.size_main + header.size_drft;
    for (const auto & ckpt : checkpoints) {
        server_cache_disk_checkpoint ckpt_header;
        ckpt_header.n_tokens  = ckpt->n_tokens;
        ckpt_header.pos_min   = ckpt->pos_min;
        ckpt_header.pos_max   = ckpt->pos_max;
        ckpt_header.size_tgt  = ckpt->tgt_size();
        ckpt_header.size_dft  = ckpt->dft_size();
        ckpt_header.size_spec = ckpt->data_spec.size();

        bool ok = append_file_bytes(path_tmp, &ckpt_header, sizeof(ckpt_header), offset);
        if (ok && ckpt_header.size_tgt > 0) {
            ok = ckpt->write_tgt_file(path_tmp.string(), offset);
            offset += ckpt_header.size_tgt;
        }
        if (ok && ckpt_header.size_dft > 0) {
            ok = ckpt->write_dft_file(path_tmp.string(), offset);
            offset += ckpt_header.size_dft;
        }
        if (ok && ckpt_header.size_spec > 0) {
            ok = append_file_bytes(path_tmp, ckpt->data_spec.data(), ckpt_header.size_spec, offset);
        }
        if (!ok) {
            SRV_ERR("failed to write context checkpoint payload to '%s'\n", path.string().c_str());
            fs::remove(path_tmp, ec);
            return false;
        }
    }

    if (offset != size_file || fs::file_size(path_tmp, ec) != size_file) {
        SRV_ERR("failed to write '%s'\n", path_tmp.string().c_str());
        fs::remove(path_tmp, ec);
        return false;
    }

    // a reader never sees a half written file
    fs::rename(path_tmp, path, ec);
    if (ec) {
        SRV_ERR("failed to rename '%s': %s\n", path_tmp.string().c_str(), ec.message().c_str());
        fs::remove(path_tmp, ec);
        return false;
    }

    server_prompt_cache_disk_entry entry;
    entry.name   = name;
    entry.size   = size_file;
    entry.t_used = fs::last_write_time(path, ec);

    // same as what refresh() reads from the file, a clone would also copy the media data
    llama_tokens packed(tokens_data.size() / sizeof(llama_token));
    memcpy(packed.data(), tokens_data.data(), tokens_data.size());
    entry.tokens = server_tokens::deserialize(packed, has_mtmd);

    for (auto it = entries.begin(); it != entries.end();) {
        const size_t n_cur = it->tokens.size();
        if (0 < n_cur && n_cur < tokens.size() && tokens.get_common_prefix(it->tokens) == n_cur) {
            SRV_TRC(" - removing obsolete prompt with length %zu from disk, '%s'\n", n_cur, it->name.c_str());
            it = remove(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        while (!entries.empty() && size() > limit_size - size_file) {
            SRV_TRC(" - making room on disk, removing oldest file '%s' (size = %.3f MiB)\n",
                    entries.front().name.c_str(), entries.front().size / (1024.0 * 1024.0));
            remove(entries.begin());
            stats.n_evictions++;
        }
    }

    entries.push_back(std::move(entry));
    dir_mtime = fs::last_write_time(dir, ec);

    const int64_t t_elapsed = ggml_time_us() - t_start;
    stats.n_saves++;
    stats.size_saved += size_file;
    stats.t_save     += t_elapsed;

    SRV_INF("saved prompt with %zu tokens to disk, %.3f MiB, '%s' (%.2f ms, %.1f MiB/s, %zu checkpoint(s))\n",
            tokens.size(), size_file / (1024.0 * 1024.0), path.string().c_str(),
            t_elapsed / 1000.0, mib_per_second(size_file, t_elapsed), checkpoints.size());

    return true;
}

static bool is_better_match(size_t lcp, float f_keep, size_t lcp_best, float f_keep_best) {
    return f_keep >= 0.25f && f_keep > f_keep_best && lcp > lcp_best;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min) {
    auto   it_best       = entries.end();
    size_t n_prefix_best = n_prefix_min + min_tokens;

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        const size_t n_cur = it->tokens.size();
        if (n_cur == 0 || n_cur > n_tokens_max) {
            continue;
        }

        const size_t n_prefix_cur = tokens.get_common_prefix(it->tokens);

        if (is_better_match(n_prefix_cur, float(n_prefix_cur) / n_cur, n_prefix_best, f_keep_min)) {
            n_prefix_best = n_prefix_cur;
            it_best       = it;
        }
    }

    return it_best;
}

bool server_prompt_cache_disk::has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min) {
    return find(tokens, n_prefix_min, n_tokens_max, f_keep_min) != entries.end();
}

bool server_prompt_cache_disk::load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, float f_keep_min) {
    if (find(tokens, n_prefix_min, n_tokens_max, f_keep_min) == entries.end()) {
        std::error_code ec;
        if (fs::last_write_time(dir, ec) == dir_mtime && !ec) {
            return false;
        }
    }

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    const auto it = find(tokens, n_prefix_min, n_tokens_max, f_keep_min);
    if (it == entries.end()) {
        return false;
    }

    SRV_TRC(" - found better prompt on disk with length %zu\n", it->tokens.size());

    return read(it, state);
}

size_t server_prompt_cache_disk::save_step(size_t n_tokens) const {
    if (save_step_tokens > 0) {
        return (size_t) save_step_tokens;
    }
    // keep write amplification bounded for long contexts, without losing more than a few minutes of prompt processing
    return std::max(CACHE_DISK_SAVE_MIN_STEP_TOKENS, std::min(CACHE_DISK_SAVE_MAX_AUTO_STEP_TOKENS, n_tokens / 8));
}

bool server_prompt_cache_disk::save_from_context(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_seq,
                                                 bool force, bool * skipped, bool * covered) {
    if (skipped) {
        *skipped = false;
    }
    if (covered) {
        *covered = false;
    }
    const auto & tokens = prompt.tokens;
    if (!ctx_tgt || tokens.empty()) {
        return false;
    }
    if (!are_lora_equal(prompt.lora, lora)) {
        stats.n_skips_lora++;
        return false;
    }
    if (tokens.size() < (size_t) min_tokens) {
        stats.n_skips_min_tokens++;
        return false;
    }

    const std::string name = make_name(compat, tokens.get_hash());

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    if (skip_save(tokens, name, force, skipped, covered)) {
        return true;
    }

    const auto checkpoints = select_checkpoints(prompt);

    const size_t size_main  = llama_state_seq_get_size_ext(ctx_tgt, id_seq, LLAMA_STATE_SEQ_FLAGS_NONE);
    const size_t size_drft  = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id_seq, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
    if (size_main == 0 || (ctx_dft && size_drft == 0)) {
        return false;
    }

    std::vector<char> tokens_data;
    try {
        tokens_data = tokens.serialize();
    } catch (const std::exception & e) {
        SRV_WRN("failed to serialize the prompt: %s\n", e.what());
        return false;
    }

    server_cache_disk_header header;
    header.n_tokens      = tokens.size();
    header.n_checkpoints = checkpoints.size();
    header.size_tokens   = tokens_data.size();
    header.size_main     = size_main;
    header.size_drft     = size_drft;

    for (const auto & ckpt : checkpoints) {
        header.size_checkpoints += sizeof(server_cache_disk_checkpoint) + ckpt->tgt_size() + ckpt->dft_size() + ckpt->data_spec.size();
    }

    const size_t size_file = sizeof(header) + header.size_tokens + header.size_main + header.size_drft + header.size_checkpoints;
    if (limit_size > 0 && size_file > limit_size) {
        stats.n_skips_quota++;
        SRV_WRN(" - prompt size %.3f MiB exceeds disk cache size limit %.3f MiB, skipping\n",
                size_file / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return false;
    }

    const int64_t t_start = ggml_time_us();
    const fs::path path     = dir / name;
    const fs::path path_tmp = dir / (name + FILE_EXT_TMP);
    std::error_code ec;

    SRV_INF("streaming prompt to disk, '%s' (n_tokens = %zu, %.3f MiB: target %.3f, draft %.3f, checkpoints %.3f, %zu checkpoint(s))\n",
            path_tmp.string().c_str(), tokens.size(), size_file / (1024.0 * 1024.0),
            header.size_main / (1024.0 * 1024.0), header.size_drft / (1024.0 * 1024.0),
            header.size_checkpoints / (1024.0 * 1024.0), checkpoints.size());

    {
        std::ofstream out(path_tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            SRV_ERR("failed to create '%s'\n", path_tmp.string().c_str());
            return false;
        }
        write_bytes(out, &header, sizeof(header));
        write_bytes(out, tokens_data.data(), tokens_data.size());
        out.close();
        if (!out.good()) {
            SRV_ERR("failed to write '%s'\n", path_tmp.string().c_str());
            fs::remove(path_tmp, ec);
            return false;
        }
    }

    const size_t offset_main = sizeof(header) + header.size_tokens;
    const size_t offset_drft = offset_main + header.size_main;
    const size_t offset_ckpt = offset_drft + header.size_drft;

    if (llama_state_seq_get_data_file(ctx_tgt, path_tmp.string().c_str(), offset_main, id_seq, LLAMA_STATE_SEQ_FLAGS_NONE) != size_main) {
        SRV_ERR("failed to stream the target state to '%s'\n", path_tmp.string().c_str());
        fs::remove(path_tmp, ec);
        return false;
    }
    if (ctx_dft) {
        if (llama_state_seq_get_data_file(ctx_dft, path_tmp.string().c_str(), offset_drft, id_seq, LLAMA_STATE_SEQ_FLAGS_NONE) != size_drft) {
            SRV_ERR("failed to stream the draft state to '%s'\n", path_tmp.string().c_str());
            fs::remove(path_tmp, ec);
            return false;
        }
    }

    uint64_t offset = offset_ckpt;
    for (const auto & ckpt : checkpoints) {
        server_cache_disk_checkpoint ckpt_header;
        ckpt_header.n_tokens  = ckpt->n_tokens;
        ckpt_header.pos_min   = ckpt->pos_min;
        ckpt_header.pos_max   = ckpt->pos_max;
        ckpt_header.size_tgt  = ckpt->tgt_size();
        ckpt_header.size_dft  = ckpt->dft_size();
        ckpt_header.size_spec = ckpt->data_spec.size();

        bool ok = append_file_bytes(path_tmp, &ckpt_header, sizeof(ckpt_header), offset);
        if (ok && ckpt_header.size_tgt > 0) {
            ok = ckpt->write_tgt_file(path_tmp.string(), offset);
            offset += ckpt_header.size_tgt;
        }
        if (ok && ckpt_header.size_dft > 0) {
            ok = ckpt->write_dft_file(path_tmp.string(), offset);
            offset += ckpt_header.size_dft;
        }
        if (ok && ckpt_header.size_spec > 0) {
            ok = append_file_bytes(path_tmp, ckpt->data_spec.data(), ckpt_header.size_spec, offset);
        }
        if (!ok) {
            SRV_ERR("failed to append checkpoint payload to '%s'\n", path_tmp.string().c_str());
            fs::remove(path_tmp, ec);
            return false;
        }
    }
    if (offset != size_file || fs::file_size(path_tmp, ec) != size_file) {
        SRV_ERR("failed to append checkpoints to '%s'\n", path_tmp.string().c_str());
        fs::remove(path_tmp, ec);
        return false;
    }

    fs::rename(path_tmp, path, ec);
    if (ec) {
        SRV_ERR("failed to rename '%s': %s\n", path_tmp.string().c_str(), ec.message().c_str());
        fs::remove(path_tmp, ec);
        return false;
    }

    server_prompt_cache_disk_entry entry;
    entry.name   = name;
    entry.size   = size_file;
    entry.t_used = fs::last_write_time(path, ec);
    llama_tokens packed(tokens_data.size() / sizeof(llama_token));
    if (!packed.empty()) {
        memcpy(packed.data(), tokens_data.data(), tokens_data.size());
    }
    entry.tokens = server_tokens::deserialize(packed, has_mtmd);

    for (auto it = entries.begin(); it != entries.end();) {
        const size_t n_cur = it->tokens.size();
        if (0 < n_cur && n_cur < tokens.size() && tokens.get_common_prefix(it->tokens) == n_cur) {
            it = remove(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        while (!entries.empty() && size() > limit_size - size_file) {
            remove(entries.begin());
            stats.n_evictions++;
        }
    }

    entries.push_back(std::move(entry));
    dir_mtime = fs::last_write_time(dir, ec);
    const int64_t t_elapsed = ggml_time_us() - t_start;
    stats.n_saves++;
    stats.size_saved += size_file;
    stats.t_save     += t_elapsed;
    SRV_INF("saved prompt with %zu tokens to disk, %.3f MiB, '%s' (%.2f ms, %.1f MiB/s, %zu checkpoint(s))\n",
            tokens.size(), size_file / (1024.0 * 1024.0), path.string().c_str(),
            t_elapsed / 1000.0, mib_per_second(size_file, t_elapsed), checkpoints.size());
    return true;
}

bool server_prompt_cache_disk::load_into_context(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min,
                                                 llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_seq,
                                                 server_prompt & prompt_out, bool & found) {
    found = false;
    if (!ctx_tgt) {
        return false;
    }

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    const auto it = find(tokens, n_prefix_min, n_tokens_max, f_keep_min);
    if (it == entries.end()) {
        return false;
    }

    if (limit_size > 0 && it->size > limit_size) {
        SRV_WRN("skipping '%s': size %.3f MiB exceeds disk cache limit %.3f MiB\n",
                it->name.c_str(), it->size / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return false;
    }

    const int64_t t_start = ggml_time_us();
    const std::string path = (dir / it->name).string();
    server_prompt prompt_new;
    try {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            return false;
        }
        server_prompt_cache_disk_entry cur;
        cur.name = it->name;
        cur.size = it->size;
        const auto header = read_header(in, compat, has_mtmd, cur);

        const uint64_t state_size = header.size_main + header.size_drft + header.size_checkpoints;
        if (limit_size > 0 && state_size > limit_size) {
            SRV_WRN("skipping '%s': state size %.3f MiB exceeds disk cache limit %.3f MiB\n",
                    it->name.c_str(), state_size / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
            return false;
        }
        const bool has_drft = header.size_drft > 0;
        if (has_drft != (ctx_dft != nullptr)) {
            SRV_WRN("%s", "cached prompt does not match the draft context, skipping\n");
            return false;
        }
        found = true;

        SRV_INF("loading prompt from disk, '%s' (n_tokens = %llu, %.3f MiB: target %.3f, draft %.3f, checkpoints %.3f, %llu checkpoint(s))\n",
                path.c_str(), (unsigned long long) header.n_tokens, it->size / (1024.0 * 1024.0),
                header.size_main / (1024.0 * 1024.0), header.size_drft / (1024.0 * 1024.0),
                header.size_checkpoints / (1024.0 * 1024.0), (unsigned long long) header.n_checkpoints);

        const uint64_t offset_main = sizeof(header) + header.size_tokens;
        const uint64_t offset_drft = offset_main + header.size_main;
        const uint64_t offset_ckpt = offset_drft + header.size_drft;

        // the checkpoint section follows the state payload
        // a hard link pins the cache inode without copying its checkpoint payloads
        std::shared_ptr<common_checkpoint_file_ref> ckpt_owner;
        if (header.n_checkpoints > 0 && header.size_checkpoints > 0) {
            static std::atomic<uint64_t> link_id{1};
            const uint64_t id = link_id.fetch_add(1, std::memory_order_relaxed);
#if defined(_WIN32)
            const int pid = 0;
#else
            const int pid = (int) getpid();
#endif
            const fs::path link_path = dir / (".pin-" + std::to_string(pid) + "-" + std::to_string(id));
            std::error_code ec_link;
            fs::create_hard_link(path, link_path, ec_link);
            if (!ec_link) {
                ckpt_owner = std::make_shared<common_checkpoint_file_ref>();
                ckpt_owner->path = link_path.string();
                SRV_INF("linked checkpoint payloads '%s' -> '%s' (%.3f MiB)\n",
                        path.c_str(), ckpt_owner->path.c_str(), header.size_checkpoints / (1024.0 * 1024.0));
            } else {
                SRV_WRN("failed to link checkpoint payloads from '%s': %s, copying them\n",
                        path.c_str(), ec_link.message().c_str());
            }
        }

        std::list<std::shared_ptr<common_prompt_checkpoint>> checkpoints;
        uint64_t remaining = header.size_checkpoints;
        uint64_t pos = offset_ckpt;

        auto make_payload = [&](uint64_t size, uint64_t payload_offset, const char * suffix) {
            if (size == 0) {
                return std::shared_ptr<common_checkpoint_disk_file>();
            }
            auto out = std::make_shared<common_checkpoint_disk_file>();
            out->size = size;
            if (ckpt_owner) {
                out->owner  = ckpt_owner;
                out->offset = payload_offset;
                return out;
            }
            // fallback for filesystems without hard links: copy the payload to a side file
            static std::atomic<uint64_t> spill_id{1};
            const uint64_t id = spill_id.fetch_add(1, std::memory_order_relaxed);
            out->path = (dir / (".ckpt-" + std::to_string(id) + suffix)).string();
            in.seekg((std::streamoff) payload_offset, std::ios::beg);
            if (!in) {
                throw std::runtime_error("cannot seek to a checkpoint payload");
            }
            std::ofstream os(out->path, std::ios::binary | std::ios::trunc);
            if (!os) {
                throw std::runtime_error("failed to create a checkpoint spill file");
            }
            static constexpr size_t buf_size = 1024 * 1024;
            std::vector<char> buf(std::min<uint64_t>(buf_size, std::max<uint64_t>(1, size)));
            uint64_t left = size;
            while (left > 0) {
                const size_t n = (size_t) std::min<uint64_t>(left, buf.size());
                in.read(buf.data(), (std::streamsize) n);
                if (!in) {
                    throw std::runtime_error("cannot read a checkpoint payload");
                }
                os.write(buf.data(), (std::streamsize) n);
                if (!os) {
                    throw std::runtime_error("failed to write a checkpoint spill file");
                }
                left -= n;
            }
            os.close();
            if (!os.good()) {
                throw std::runtime_error("failed to write a checkpoint spill file");
            }
            SRV_INF("copied checkpoint payload to '%s' (%.3f MiB)\n", out->path.c_str(), size / (1024.0 * 1024.0));
            return out;
        };

        for (uint64_t i = 0; i < header.n_checkpoints; i++) {
            server_cache_disk_checkpoint ckpt_header;
            if (sizeof(ckpt_header) > remaining) {
                throw std::runtime_error("invalid checkpoint size");
            }
            in.seekg((std::streamoff) pos, std::ios::beg);
            if (!in) {
                throw std::runtime_error("cannot seek to a checkpoint header");
            }
            read_bytes(in, &ckpt_header, sizeof(ckpt_header));
            pos += sizeof(ckpt_header);
            remaining -= sizeof(ckpt_header);

            if (ckpt_header.size_tgt > remaining) {
                throw std::runtime_error("invalid checkpoint size");
            }
            const uint64_t offset_tgt = pos;
            pos += ckpt_header.size_tgt;
            remaining -= ckpt_header.size_tgt;

            if (ckpt_header.size_dft > remaining) {
                throw std::runtime_error("invalid checkpoint size");
            }
            const uint64_t offset_dft = pos;
            pos += ckpt_header.size_dft;
            remaining -= ckpt_header.size_dft;

            if (ckpt_header.size_spec > remaining) {
                throw std::runtime_error("invalid checkpoint size");
            }
            const uint64_t offset_spec = pos;
            pos += ckpt_header.size_spec;
            remaining -= ckpt_header.size_spec;

            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->id_task  = -1;
            ckpt->n_tokens = ckpt_header.n_tokens;
            ckpt->pos_min  = ckpt_header.pos_min;
            ckpt->pos_max  = ckpt_header.pos_max;

            ckpt->data_tgt_disk = make_payload(ckpt_header.size_tgt, offset_tgt, ".tgt");
            ckpt->data_dft_disk = make_payload(ckpt_header.size_dft, offset_dft, ".dft");
            if (ckpt_header.size_spec > 0) {
                ckpt->data_spec.resize(ckpt_header.size_spec);
                in.seekg((std::streamoff) offset_spec, std::ios::beg);
                if (!in) {
                    throw std::runtime_error("cannot seek to a checkpoint spec payload");
                }
                read_bytes(in, ckpt->data_spec.data(), ckpt_header.size_spec);
            }
            checkpoints.push_back(std::move(ckpt));
        }
        if (remaining != 0) {
            throw std::runtime_error("invalid checkpoint size");
        }

        if (header.size_main == 0 || llama_state_seq_set_data_file(ctx_tgt, path.c_str(), offset_main, header.size_main, id_seq, LLAMA_STATE_SEQ_FLAGS_NONE) != header.size_main) {
            throw std::runtime_error("failed to restore the target state");
        }
        if (has_drft && llama_state_seq_set_data_file(ctx_dft, path.c_str(), offset_drft, header.size_drft, id_seq, LLAMA_STATE_SEQ_FLAGS_NONE) != header.size_drft) {
            throw std::runtime_error("failed to restore the draft state");
        }

        prompt_new.tokens = std::move(cur.tokens);
        prompt_new.checkpoints = std::move(checkpoints);
        prompt_new.n_system = -1;
        prompt_new.last_user_pos = -1;
    } catch (const std::ios_base::failure & e) {
        SRV_WRN("removing invalid '%s': %s\n", it->name.c_str(), e.what());
        remove(it);
        return false;
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::exception & e) {
        SRV_WRN("removing invalid '%s': %s\n", it->name.c_str(), e.what());
        remove(it);
        return false;
    }

    prompt_new.lora = lora;
    prompt_out = std::move(prompt_new);

    const int64_t t_elapsed = ggml_time_us() - t_start;
    stats.n_loads++;
    stats.size_loaded += it->size;
    stats.t_load      += t_elapsed;
    touch(it);
    SRV_INF("loaded prompt with %zu tokens from disk, %.3f MiB, '%s' (%.2f ms, %.1f MiB/s, %zu checkpoint(s))\n",
            it->tokens.size(), it->size / (1024.0 * 1024.0), path.c_str(),
            t_elapsed / 1000.0, mib_per_second(it->size, t_elapsed), prompt_out.checkpoints.size());
    return true;
}

bool server_prompt_cache_disk::read(entry_list::iterator it, server_prompt_cache_state & state) {
    server_prompt_cache_state res;

    if (limit_size > 0 && it->size > limit_size) {
        SRV_WRN("skipping '%s': size %.3f MiB exceeds disk cache limit %.3f MiB\n",
                it->name.c_str(), it->size / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return false;
    }

    const int64_t t_start = ggml_time_us();
    const std::string path = (dir / it->name).string();
    uint64_t n_ckpt = 0;

    try {
        std::ifstream in(path, std::ios::binary);

        server_prompt_cache_disk_entry cur;
        cur.name = it->name;
        cur.size = it->size;
        const auto header = read_header(in, compat, has_mtmd, cur);
        n_ckpt = header.n_checkpoints;

        const uint64_t state_size = header.size_main + header.size_drft + header.size_checkpoints;
        if (limit_size > 0 && state_size > limit_size) {
            SRV_WRN("skipping '%s': state size %.3f MiB exceeds disk cache limit %.3f MiB\n",
                    it->name.c_str(), state_size / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
            return false;
        }
        const size_t mem_available = llama_get_memory_available();
        if (mem_available > 0 && state_size > mem_available / 2) {
            SRV_WRN("skipping '%s': state size %.3f MiB exceeds available memory budget %.3f MiB\n",
                    it->name.c_str(), state_size / (1024.0 * 1024.0), mem_available / 2 / (1024.0 * 1024.0));
            return false;
        }

        SRV_INF("reading prompt from disk into RAM cache, '%s' (n_tokens = %zu, %.3f MiB: target %.3f, draft %.3f, checkpoints %.3f, %llu checkpoint(s))\n",
                path.c_str(), it->tokens.size(), it->size / (1024.0 * 1024.0),
                header.size_main / (1024.0 * 1024.0), header.size_drft / (1024.0 * 1024.0),
                header.size_checkpoints / (1024.0 * 1024.0), (unsigned long long) header.n_checkpoints);

        res.prompt.tokens = std::move(cur.tokens);

        res.data.main.resize(header.size_main);
        res.data.drft.resize(header.size_drft);
        read_bytes(in, res.data.main.data(), header.size_main);
        read_bytes(in, res.data.drft.data(), header.size_drft);

        uint64_t remaining = header.size_checkpoints;
        for (uint64_t i = 0; i < header.n_checkpoints; i++) {
            server_cache_disk_checkpoint ckpt_header;
            consume_bytes(remaining, sizeof(ckpt_header));
            read_bytes(in, &ckpt_header, sizeof(ckpt_header));
            consume_bytes(remaining, ckpt_header.size_tgt);
            consume_bytes(remaining, ckpt_header.size_dft);
            consume_bytes(remaining, ckpt_header.size_spec);

            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->n_tokens = ckpt_header.n_tokens;
            ckpt->pos_min  = ckpt_header.pos_min;
            ckpt->pos_max  = ckpt_header.pos_max;
            ckpt->data_tgt.resize(ckpt_header.size_tgt);
            ckpt->data_dft.resize(ckpt_header.size_dft);
            ckpt->data_spec.resize(ckpt_header.size_spec);
            read_bytes(in, ckpt->data_tgt.data(), ckpt_header.size_tgt);
            read_bytes(in, ckpt->data_dft.data(), ckpt_header.size_dft);
            read_bytes(in, ckpt->data_spec.data(), ckpt_header.size_spec);

            res.prompt.checkpoints.push_back(std::move(ckpt));
        }
        if (remaining != 0) {
            throw std::runtime_error("invalid checkpoint size");
        }
    } catch (const std::ios_base::failure & e) {
        SRV_WRN("skipping '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::exception & e) {
        SRV_WRN("removing '%s': %s\n", it->name.c_str(), e.what());
        remove(it);
        return false;
    }

    const int64_t t_elapsed = ggml_time_us() - t_start;
    SRV_INF("loaded prompt with %zu tokens from disk, %.3f MiB, '%s' (%.2f ms, %.1f MiB/s, %llu checkpoint(s))\n",
            it->tokens.size(), it->size / (1024.0 * 1024.0), path.c_str(),
            t_elapsed / 1000.0, mib_per_second(it->size, t_elapsed), (unsigned long long) n_ckpt);

    stats.n_loads++;
    stats.size_loaded += it->size;
    stats.t_load      += t_elapsed;

    touch(it);

    state = std::move(res);

    return true;
}

template <typename T>
static void compat_add(std::string & buf, const T & value) {
    static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
    buf.append((const char *) &value, sizeof(value));
}

static void compat_add(std::string & buf, const std::string & value) {
    compat_add(buf, (uint64_t) value.size());
    buf += value;
}

// a file is known by its path, size and time, reading a model to hash it takes too long
static void compat_add_file(std::string & buf, const std::string & path) {
    std::error_code ec;
    compat_add(buf, path);
    compat_add(buf, (uint64_t) (path.empty() ? 0 : fs::file_size(path, ec)));
    compat_add(buf, (int64_t)  (path.empty() ? 0 : fs::last_write_time(path, ec).time_since_epoch().count()));
}

std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft) {
    std::string buf;

    compat_add(buf, id_tgt);
    compat_add_file(buf, params.model.path);
    compat_add_file(buf, params.mmproj.path);
    compat_add_file(buf, params.speculative.draft.mparams.path);
    compat_add(buf, (uint8_t) id_dft.has_value());
    if (id_dft) {
        compat_add(buf, *id_dft);
        compat_add(buf, (uint64_t) params.speculative.types.size());
        for (const auto type : params.speculative.types) {
            compat_add(buf, (int32_t) type);
        }
    }

    for (const auto & lora : params.lora_adapters) {
        compat_add_file(buf, lora.path);
        compat_add(buf, lora.scale);
    }

    for (const auto & cvec : params.control_vectors) {
        compat_add_file(buf, cvec.fname);
        compat_add(buf, cvec.strength);
    }
    compat_add(buf, params.control_vector_layer_start);
    compat_add(buf, params.control_vector_layer_end);

    compat_add(buf, (uint8_t) params.swa_full);

    return hash_sha256_hex(buf.data(), buf.size()).substr(0, 16);
}

//
// server_prompt_cache
//

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_INF(" - prompt is already in the RAM cache, skipping (n_tokens = %zu)\n", prompt.tokens.size());
            return nullptr;
        }
    }

    // device and disk checkpoint payloads have their own budgets; only host memory counts towards the RAM cache
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt->host_size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    const size_t mem_available = llama_get_memory_available();
    if (mem_available > 0 && state_size_new > mem_available / 2) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds available memory budget %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), mem_available / 2 / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    states.front().size() / (1024.0 * 1024.0));

            pop_oldest();
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ prompt.clone(),
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    return &states.back();
}

void server_prompt_cache::save_to_disk(const server_prompt_cache_state & state) {
    if (disk) {
        disk->save(state);
    }
}

void server_prompt_cache::flush_to_disk() {
    for (const auto & state : states) {
        save_to_disk(state);
    }
}

void server_prompt_cache::pop_oldest() {
    save_to_disk(states.front());
    states.pop_front();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_best) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size();
    float f_sim_best = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        if (is_better_match(lcp_cur, f_keep_cur, lcp, f_keep_best)) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot) const {
    int lcp = 0;
    float f_keep = -1.0f;
    if (find_better(prompt, tokens_new, lora_new, lcp, f_keep) != states.cend()) {
        return true;
    }

    return disk && !lora_should_clear_cache(disk->lora, lora_new) && disk->has_better(tokens_new, lcp, n_ctx_slot, f_keep);
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot) {
    int lcp_best = 0;
    float f_keep_best = -1.0f;
    auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best, f_keep_best);

    if (disk && !lora_should_clear_cache(disk->lora, lora_new)) {
        bool found = false;
        server_prompt prompt_disk;
        const int64_t t_start = ggml_time_us();
        const bool ok = disk->load_into_context(tokens_new, lcp_best, n_ctx_slot, f_keep_best,
                                                ctx_tgt, ctx_dft, id_slot, prompt_disk, found);
        if (found) {
            if (!ok) {
                SRV_WRN("%s", "failed to restore prompt from disk\n");
                return false;
            }
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_DISK_LOAD__\n");
            prompt_disk.lora = disk->lora;
            if ((size_t) prompt_disk.tokens.get_common_prefix(tokens_new) == prompt_disk.tokens.size()) {
                SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
            }
            prompt = std::move(prompt_disk);
            SRV_INF("slot %d: prompt cache hit on disk, n_tokens = %zu, checkpoints = %zu, restore took %.2f ms\n",
                    id_slot, prompt.tokens.size(), prompt.checkpoints.size(), (ggml_time_us() - t_start) / 1000.0);
            return true;
        }
    }

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();
        const size_t n_tokens = it_best->prompt.tokens.size();
        const size_t state_size = it_best->size();
        const size_t n_ckpt = it_best->prompt.checkpoints.size();

        const bool has_draft_state = !it_best->data.drft.empty();
        if (has_draft_state != (ctx_dft != nullptr)) {
            SRV_WRN("%s", "cached prompt does not match the draft context, skipping\n");
            states.erase(it_best);
            return true;
        }

        {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (ctx_dft) {
                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);

        states.erase(it_best);

        SRV_INF("slot %d: prompt cache hit on RAM, n_tokens = %zu, state = %.3f MiB, checkpoints = %zu, restore took %.2f ms\n",
                id_slot, n_tokens, state_size / (1024.0 * 1024.0), n_ckpt, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            pop_oldest();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            pop_oldest();
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // a new request would take the cells that a paused request needs to resume, so it waits
    for (const auto & slot : slots) {
        if (slot.is_paused) {
            return {};
        }
    }

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;
        int32_t n_keep = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;
                n_keep = lcp_len;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const int32_t n_tokens = ret->prompt->n_tokens();
            const float f_keep = n_tokens > 0 ? float(n_keep) / n_tokens : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // without the last user message of the slot, the task belongs to another conversation
            const bool is_other = n_keep < ret->prompt->last_user_end && n_tokens - n_keep >= n_save_min;

            // if we are about to lose another conversation or a large portion of the existing context - save it in the prompt cache
            if (is_other || f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora, ret->n_ctx);

    return { ret->id, update_cache };
}

int32_t server_prompt::get_shareable_prefix(const server_tokens & input, bool exact) const {
    const int32_t n = tokens.get_common_prefix(input);
    const bool has_new_tokens = n < (int32_t) input.size();
    if (!exact || n == 0 || (n == n_tokens() && has_new_tokens)) {
        return n;
    }

    // the live state is past the split, only a checkpoint can be shared
    return get_reuse(n, has_new_tokens, 0, INT32_MAX).n_past;
}

server_slot_donor server_slot_sched::select_donor(const std::vector<server_slot_info> & slots, const server_task & task, int id_slot, int32_t n_have) const {
    server_slot_donor ret;

    int32_t n_done_best = 0;

    for (const auto & slot : slots) {
        if (!slot.can_donate || !slot.is_processing || slot.task == nullptr || slot.id == id_slot) {
            continue;
        }

        // what the slot has now, and what it has once its prompt is processed
        const int32_t n_done = slot.prompt->get_shareable_prefix(task.tokens, donor_exact);
        int32_t       n_cur  = slot.task->tokens.get_common_prefix(task.tokens);

        if (donor_exact) {
            // the task needs at least 1 token of its own to evaluate [TAG_PROMPT_LOGITS]
            if (n_cur > 0 && n_cur == (int32_t) task.tokens.size()) {
                n_cur--;

                // the split would be inside a media chunk
                if (task.tokens[n_cur] == LLAMA_TOKEN_NULL) {
                    n_cur = 0;
                }
            }

            // the slot is already past the shared tokens
            if (slot.n_task_done > n_cur) {
                n_cur = 0;
            }
        }

        n_cur = std::max(n_cur, n_done);

        SLT_TRC(slot, " - checking donor, n_tokens = %d, n_done = %d, n_have = %d\n", n_cur, n_done, n_have);

        if (n_cur < n_have + n_donor_min) {
            continue;
        }

        // the longest prefix wins, then the slot that is the furthest along
        if (n_cur > ret.n_tokens || (n_cur == ret.n_tokens && n_done > n_done_best)) {
            ret         = { slot.id, n_cur };
            n_done_best = n_done;
        }
    }

    return ret;
}

// can the request of this slot be paused and recomputed later?
static bool can_preempt(const server_slot_info & slot) {
    // an idle slot holds no request, and only plain completions are replayed: the other task types are stateless (embedding, rerank) or run their own decode loop (TTS, realtime)
    if (!slot.is_processing || !slot.task || slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
        return false;
    }

    // parallel completions (several outputs from one prompt): the children wait for the shared prefix of the parent and share its cells, pausing either side could break that hand-over
    // requests that only reuse a cached prefix are fine
    if (slot.task->is_parent() || slot.task->is_child() || slot.task->n_tokens_shared > 0) {
        return false;
    }

    // the tokens before the invocation of an aLoRA are processed without the adapter, the recompute does not
    if (slot.is_alora) {
        return false;
    }

    if (slot.is_paused) {
        // only when the recompute is under way, otherwise it holds no cells
        if (slot.prompt->n_tokens() == 0) {
            return false;
        }
    } else if (!slot.is_running) {
        return false;
    }

    return slot.is_text_only;
}

// is the request of this slot running and able to release cells when it ends?
static bool can_release_cells(const server_slot_info & slot) {
    if (!slot.is_processing || slot.audio_wait) {
        return false;
    }

    // they drive their own decode loop and may stay open, nothing is gained by waiting for them
    if (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
        return false;
    }

    // paused requests that are not recomputing yet do not run
    return !slot.is_paused || slot.prompt->n_tokens() > 0;
}

int server_slot_sched::select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const {
    GGML_ASSERT(slots.size() == n_undecoded.size());

    const server_slot_info * victim = nullptr;
    int32_t n_cached_victim = 0;
    int n_candidates = 0;

    for (size_t i = 0; i < slots.size(); i++) {
        const auto & slot = slots[i];

        if (!can_preempt(slot)) {
            continue;
        }

        // tokens of this slot with cells in the cache
        const int32_t n_cached = slot.prompt->n_tokens() - n_undecoded[i];
        GGML_ASSERT(n_cached >= 0);

        // a request with nothing in the cache frees nothing
        if (n_cached == 0) {
            continue;
        }

        n_candidates++;

        // pause the newest request
        if (!victim || slot.task->id > victim->task->id) {
            victim = &slot;
            n_cached_victim = n_cached;
        }
    }

    if (!victim) {
        return -1;
    }

    // the request that cannot get a cell is the only one that can be paused, it waits for the others that cannot be paused, unless they do not exist: then it does not fit on its own
    if (n_candidates == 1 && victim->id == id_failed) {
        const bool has_others = std::any_of(slots.begin(), slots.end(), [&](const server_slot_info & slot) {
            return slot.id != victim->id && can_release_cells(slot);
        });

        if (!has_others) {
            return -1;
        }
    }

    SLT_WRN(*victim, "KV cache is full, pausing the request to recompute it later, n_tokens = %d, n_slots_busy = %d\n", n_cached_victim, n_candidates);

    return victim->id;
}

bool server_slot_sched::can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const {
    const server_slot_info * slot = nullptr;
    for (const auto & other : slots) {
        if (other.id == id_slot) {
            slot = &other;
            break;
        }
    }

    GGML_ASSERT(slot);

    if (slot->prompt->n_tokens() > 0) {
        return true; // recompute under way
    }

    // tokens held by the running requests, each one also needs a cell for its next token
    // a request that recomputes is going to hold all of its tokens again
    int64_t n_others = 0;

    for (const auto & other : slots) {
        if (other.id != slot->id && can_release_cells(other)) {
            n_others += (other.is_paused ? other.n_preempt_tokens : other.prompt->n_tokens()) + 1;
        }
    }

    if (n_others == 0) {
        return true;
    }

    // the recompute would fill the cache and pause a request again, which wastes the work
    return slot->preempt_epoch != n_release &&
           n_others + (int64_t) slot->n_preempt_tokens + 1 <= (int64_t) n_ctx;
}
