CXX      = g++
CXXFLAGS = -O2 -std=c++17 -Wall

all: ising_geodesic_flatspace ising_geodesic_ads2

ising_geodesic_flatspace: ising_geodesic_flatspace.cc geodesic.h lattice.h ising.h rng.h statistics.h
	$(CXX) $(CXXFLAGS) -o $@ $<

ising_geodesic_ads2: ising_geodesic_ads2.cc ads2.h geodesic.h lattice.h ising.h rng.h statistics.h
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -f ising_geodesic_flatspace ising_geodesic_ads2
