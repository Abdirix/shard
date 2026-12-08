#include "coordinator/session_journal.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace shard
{
namespace
{

std::string hex_encode(std::string_view text)
{
    static constexpr char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(text.size() * 2);
    for (const unsigned char value : text)
    {
        out.push_back(digits[value >> 4]);
        out.push_back(digits[value & 0x0F]);
    }
    return out;
}

std::string hex_decode(std::string_view text)
{
    if (text.size() % 2 != 0)
    {
        throw std::invalid_argument("journal prompt has an odd hex length");
    }
    const auto value = [](char digit) -> int
    {
        if (digit >= '0' && digit <= '9')
        {
            return digit - '0';
        }
        if (digit >= 'a' && digit <= 'f')
        {
            return digit - 'a' + 10;
        }
        throw std::invalid_argument("journal prompt has a bad hex digit");
    };
    std::string out;
    out.reserve(text.size() / 2);
    for (std::size_t index = 0; index < text.size(); index += 2)
    {
        out.push_back(static_cast<char>((value(text[index]) << 4) | value(text[index + 1])));
    }
    return out;
}

std::vector<std::string> split_tabs(const std::string &line)
{
    std::vector<std::string> fields;
    std::size_t start = 0;
    while (start <= line.size())
    {
        const std::size_t tab = line.find('\t', start);
        fields.push_back(line.substr(start, tab - start));
        if (tab == std::string::npos)
        {
            break;
        }
        start = tab + 1;
    }
    return fields;
}

std::uint32_t parse_u32(const std::string &text)
{
    std::size_t consumed = 0;
    const unsigned long value = std::stoul(text, &consumed);
    if (consumed != text.size())
    {
        throw std::invalid_argument("journal number is invalid");
    }
    return static_cast<std::uint32_t>(value);
}

} // namespace

SessionJournal::SessionJournal(std::string path) : path_(std::move(path))
{
    if (!path_.empty())
    {
        load();
    }
}

bool SessionJournal::enabled() const noexcept
{
    return !path_.empty();
}

void SessionJournal::load()
{
    std::ifstream input(path_);
    if (!input)
    {
        return;
    }
    std::string line;
    while (std::getline(input, line))
    {
        try
        {
            const std::vector<std::string> fields = split_tabs(line);
            if (fields.size() == 3 && fields[0] == "token")
            {
                const std::uint32_t id = parse_u32(fields[1]);
                auto entry = entries_.find(id);
                if (entry != entries_.end())
                {
                    entry->second.tokens.push_back(static_cast<std::int32_t>(parse_u32(fields[2])));
                }
            }
            else if (fields.size() == 3 && fields[0] == "done")
            {
                const std::uint32_t id = parse_u32(fields[1]);
                auto entry = entries_.find(id);
                if (entry != entries_.end())
                {
                    entry->second.done = fields[2] == "ok";
                }
            }
            else if (fields.size() == 5 && fields[0] == "start")
            {
                Entry entry;
                entry.id = parse_u32(fields[1]);
                entry.layers = parse_u32(fields[2]);
                entry.max_tokens = parse_u32(fields[3]);
                entry.prompt = hex_decode(fields[4]);
                entries_[entry.id] = std::move(entry);
                next_id_ = std::max(next_id_, entries_.rbegin()->first + 1);
            }
        }
        catch (const std::exception &)
        {
            // Ignore a torn final line after a crash.
        }
    }
}

void SessionJournal::append_locked(std::string_view line) const
{
    std::ofstream output(path_, std::ios::app);
    if (!output)
    {
        throw std::runtime_error("could not append to session journal: " + path_);
    }
    output << line << '\n';
    output.flush();
}

std::uint32_t
SessionJournal::start(std::uint32_t layers, std::uint32_t max_tokens, std::string_view prompt)
{
    std::lock_guard lock(mutex_);
    Entry entry;
    entry.id = next_id_++;
    entry.layers = layers;
    entry.max_tokens = max_tokens;
    entry.prompt = std::string(prompt);
    entries_[entry.id] = entry;
    if (enabled())
    {
        std::ostringstream line;
        line << "start\t" << entry.id << '\t' << layers << '\t' << max_tokens << '\t'
             << hex_encode(prompt);
        append_locked(line.str());
    }
    return entry.id;
}

void SessionJournal::token(std::uint32_t id, std::int32_t token_value)
{
    std::lock_guard lock(mutex_);
    auto entry = entries_.find(id);
    if (entry == entries_.end())
    {
        throw std::out_of_range("unknown session id");
    }
    entry->second.tokens.push_back(token_value);
    if (enabled())
    {
        std::ostringstream line;
        line << "token\t" << id << '\t' << token_value;
        append_locked(line.str());
    }
}

void SessionJournal::finish(std::uint32_t id, bool ok)
{
    std::lock_guard lock(mutex_);
    auto entry = entries_.find(id);
    if (entry == entries_.end())
    {
        return;
    }
    entry->second.done = ok;
    if (enabled())
    {
        std::ostringstream line;
        line << "done\t" << id << '\t' << (ok ? "ok" : "failed");
        append_locked(line.str());
    }
}

std::optional<SessionJournal::Entry> SessionJournal::get(std::uint32_t id) const
{
    std::lock_guard lock(mutex_);
    const auto entry = entries_.find(id);
    if (entry == entries_.end())
    {
        return std::nullopt;
    }
    return entry->second;
}

std::vector<SessionJournal::Entry> SessionJournal::active() const
{
    std::lock_guard lock(mutex_);
    std::vector<Entry> out;
    for (const auto &[id, entry] : entries_)
    {
        (void)id;
        if (!entry.done)
        {
            out.push_back(entry);
        }
    }
    return out;
}

} // namespace shard
