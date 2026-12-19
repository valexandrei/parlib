#pragma once
#include <cstddef>
#include <vector>

// Graf neorientat in format CSR: vecinii lui v sunt adj[offsets[v] .. offsets[v+1]).
struct Graph {
    int n = 0;
    std::vector<std::size_t> offsets;  // n + 1 elemente
    std::vector<int> adj;
};

// Graf aleator cu n noduri si m muchii neorientate (pot aparea duplicate / bucle, sunt inofensive).
Graph graph_random(int n, std::size_t m, unsigned seed);

// BFS din src. dist[v] = distanta in muchii, sau -1 daca v nu e accesibil. dist: n elemente.
void bfs_seq(const Graph& g, int src, int* dist);

// BFS paralel pe nivele (level-synchronous), frontiera impartita intre thread-uri.
void bfs_omp(const Graph& g, int src, int* dist, int threads);