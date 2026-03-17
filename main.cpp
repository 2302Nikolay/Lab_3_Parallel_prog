#include <iostream>
#include <vector>
#include <thread>
#include <random>
#include <chrono>
#include <atomic>
#include <iomanip>
#include <algorithm>

using Clock = std::chrono::steady_clock;

class StartBarrier {
private:
    std::atomic<int> readyCount{0};
    std::atomic<bool> startFlag{false};
    int totalThreads;

public:
    explicit StartBarrier(int total) : totalThreads(total) {}

    void arrive_and_wait() {
        readyCount.fetch_add(1, std::memory_order_acq_rel);
        while (!startFlag.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    }

    void wait_until_all_ready() {
        while (readyCount.load(std::memory_order_acquire) < totalThreads) {
            std::this_thread::yield();
        }
    }

    void release_all() {
        startFlag.store(true, std::memory_order_release);
    }
};

std::vector<long long> generate_random_array(size_t n, int minVal = 1, int maxVal = 10) {
    std::vector<long long> arr(n);
    std::mt19937 gen(12345);
    std::uniform_int_distribution<int> dist(minVal, maxVal);

    for (size_t i = 0; i < n; ++i) {
        arr[i] = dist(gen);
    }
    return arr;
}

void prefix_sum_sequential(const std::vector<long long>& input, std::vector<long long>& output) {
    output.resize(input.size());
    if (input.empty()) return;

    output[0] = input[0];
    for (size_t i = 1; i < input.size(); ++i) {
        output[i] = output[i - 1] + input[i];
    }
}

double prefix_sum_parallel(const std::vector<long long>& input,
                           std::vector<long long>& output,
                           int numThreads) {
    size_t n = input.size();
    output.resize(n);
    if (n == 0) return 0.0;

    std::vector<long long> blockSums(numThreads, 0);
    std::vector<long long> blockOffsets(numThreads, 0);
    std::vector<std::thread> threads;
    threads.reserve(numThreads);

    StartBarrier barrier(numThreads);

    size_t blockSize = (n + numThreads - 1) / numThreads;

    auto worker_phase1 = [&](int tid) {
        size_t left = tid * blockSize;
        size_t right = std::min(n, left + blockSize);

        barrier.arrive_and_wait();

        if (left < right) {
            output[left] = input[left];
            for (size_t i = left + 1; i < right; ++i) {
                output[i] = output[i - 1] + input[i];
            }
            blockSums[tid] = output[right - 1];
        }
    };

    for (int t = 0; t < numThreads; ++t) {
        threads.emplace_back(worker_phase1, t);
    }

    barrier.wait_until_all_ready();
    auto start = Clock::now();
    barrier.release_all();

    for (auto& th : threads) {
        th.join();
    }

    for (int i = 1; i < numThreads; ++i) {
        blockOffsets[i] = blockOffsets[i - 1] + blockSums[i - 1];
    }

    threads.clear();

    auto worker_phase2 = [&](int tid) {
        size_t left = tid * blockSize;
        size_t right = std::min(n, left + blockSize);

        if (left < right) {
            long long offset = blockOffsets[tid];
            for (size_t i = left; i < right; ++i) {
                output[i] += offset;
            }
        }
    };

    for (int t = 0; t < numThreads; ++t) {
        threads.emplace_back(worker_phase2, t);
    }

    for (auto& th : threads) {
        th.join();
    }

    auto end = Clock::now();
    std::chrono::duration<double> elapsed = end - start;
    return elapsed.count();
}

bool check_equal(const std::vector<long long>& a, const std::vector<long long>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

int main() {
    unsigned int maxThreads = std::thread::hardware_concurrency();
    if (maxThreads == 0) maxThreads = 4;

    std::vector<size_t> sizes = {1000000, 5000000, 10000000};

    std::cout << "Hardware threads: " << maxThreads << "\n\n";

    for (size_t n : sizes) {
        std::cout << "Array size: " << n << "\n";

        auto input = generate_random_array(n);
        std::vector<long long> seqResult;
        std::vector<long long> parResult;

        auto t1 = Clock::now();
        prefix_sum_sequential(input, seqResult);
        auto t2 = Clock::now();
        std::chrono::duration<double> seqTime = t2 - t1;

        std::cout << std::left
                  << std::setw(10) << "Threads"
                  << std::setw(15) << "Time(s)"
                  << std::setw(15) << "Speedup"
                  << std::setw(15) << "Efficiency"
                  << std::setw(15) << "Correct"
                  << "\n";

        std::cout << std::string(70, '-') << "\n";

        std::vector<int> threadCounts = {1, 2, 4, 8};
        if ((int)maxThreads > 8) {
            threadCounts.push_back((int)maxThreads);
        }

        for (int p : threadCounts) {
            if (p > (int)maxThreads) continue;

            double parTime = prefix_sum_parallel(input, parResult, p);
            bool ok = check_equal(seqResult, parResult);

            double speedup = seqTime.count() / parTime;
            double efficiency = speedup / p;

            std::cout << std::left
                      << std::setw(10) << p
                      << std::setw(15) << parTime
                      << std::setw(15) << speedup
                      << std::setw(15) << efficiency
                      << std::setw(15) << (ok ? "yes" : "no")
                      << "\n";
        }

        std::cout << "\nSequential time: " << seqTime.count() << " s\n";
        std::cout << "\n";
    }

    return 0;
}