# pkdgrav3 run-time environment for simulations on several pawna nodes (SIM_ENV in run.conf; one-node runs use
# pkdgrav3's bench/phase0/env_pawna.sh directly). Sourced by job_sim.pbs with PKD_IO_ROOT set.
# pawna: 4 nodes x 192 cores, 755 GB, one 10 Gb/s Ethernet port each (eth0; no RDMA). Open MPI 5.0.1 of the module
# has no UCX: traffic between nodes goes through its TCP transport (pml ob1, btl tcp).
source "$PKD_IO_ROOT/pkdgrav3/bench/phase0/env_pawna.sh"
export mpirun_pegasus_args="--prefix /apps/openmpi-5.0.1 -x PATH -x LD_LIBRARY_PATH --mca pml ob1 --mca btl self,sm,tcp --mca btl_tcp_if_include eth0 --mca oob_tcp_if_include eth0"
