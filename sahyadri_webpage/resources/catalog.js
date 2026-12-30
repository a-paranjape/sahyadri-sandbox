/* Sahyadri data catalogue: what exists on the server (parquet halo catalogs, 1% .pkc subsample).
   The Gadget r1 HDF5 particle files are not listed here (the builder keeps its old behaviour for them).
   FITS halo catalogs were withdrawn on 31 Dec 2026: Parquet is the only halo format.
   "released": false  ->  shown by the builder only with  downloads.html?preview=1  (review before going public).
   Generated from scripts/web_release/publish_to_sahyadri.py (catalog command) plus hand-written status. */
const CATALOG = {
  "covariance": {"cosmo": "default2048", "n_planned": 100, "box": 200, "npart": 2048, "code": "pkdgrav3"},
  "runs": [
    {"cosmo":"default2048","real":1,"halos_parquet":["basic","extended","vahc"],"pkc_sub":[],"released":true},
    {"cosmo":"var_As_m2048","real":1,"halos_parquet":["basic","extended","vahc"],"pkc_sub":[],"released":true},
    {"cosmo":"var_As_p2048","real":1,"halos_parquet":["basic","extended","vahc"],"pkc_sub":[],"released":true},
    {"cosmo":"var_h_m2048","real":1,"halos_parquet":["basic","extended","vahc"],"pkc_sub":[],"released":true},
    {"cosmo":"var_h_p2048","real":1,"halos_parquet":["basic","extended","vahc"],"pkc_sub":[],"released":true},
    {"cosmo":"var_ns_m2048","real":1,"halos_parquet":["basic","extended","vahc"],"pkc_sub":[],"released":true},
    {"cosmo":"var_ns_p2048","real":1,"halos_parquet":["basic","extended","vahc"],"pkc_sub":[],"released":true},
    {"cosmo":"var_Om_m2048","real":1,"halos_parquet":["basic","extended","vahc"],"pkc_sub":[],"released":true},
    {"cosmo":"var_Om_p2048","real":1,"halos_parquet":["basic","extended","vahc"],"pkc_sub":[],"released":true},
    {"cosmo":"var_w_m2048","real":1,"halos_parquet":["basic","extended"],"pkc_sub":[],"released":true},
    {"cosmo":"var_w_p2048","real":1,"halos_parquet":["basic","extended"],"pkc_sub":[],"released":true},
    {"cosmo":"default2048","real":3,"halos_parquet":["basic","extended","vahc","tens"],"pkc_sub":[1],"full_snaps":[82],"released":true},
    {"cosmo":"default2048","real":4,"halos_parquet":["basic","extended","vahc","tens"],"pkc_sub":[1],"released":false},
    {"cosmo":"default2048","real":5,"halos_parquet":["basic","extended","vahc","tens"],"pkc_sub":[1],"released":false},
    {"cosmo":"default2048","real":8,"halos_parquet":["basic","extended","vahc","tens"],"pkc_sub":[1],"released":false}
  ]
};
