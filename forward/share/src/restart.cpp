// forward/share/src/restart.cpp
#include "gf/restart.hpp"

#include <hdf5.h>
#include <sys/stat.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "gf/types.hpp"

namespace gf {

namespace {

// Overwrite scalar attribute: delete if exists, then create+write
void write_scalar_attr(hid_t loc_id, const std::string& name, hid_t type_id, const void* value) {
    if (H5Aexists(loc_id, name.c_str()) > 0) {
        H5Adelete(loc_id, name.c_str());
    }
    hid_t attr_space = H5Screate(H5S_SCALAR);
    if (attr_space < 0)
        throw std::runtime_error("H5Screate failed for attr: " + name);
    hid_t attr_id =
        H5Acreate2(loc_id, name.c_str(), type_id, attr_space, H5P_DEFAULT, H5P_DEFAULT);
    if (attr_id < 0) {
        H5Sclose(attr_space);
        throw std::runtime_error("H5Acreate2 failed for attr: " + name);
    }
    herr_t status = H5Awrite(attr_id, type_id, value);
    H5Aclose(attr_id);
    H5Sclose(attr_space);
    if (status < 0)
        throw std::runtime_error("H5Awrite failed for attr: " + name);
}

// Overwrite string attribute: delete if exists, then create+write
void write_string_attr(hid_t loc_id, const std::string& name, const std::string& value) {
    if (H5Aexists(loc_id, name.c_str()) > 0) {
        H5Adelete(loc_id, name.c_str());
    }
    hid_t str_type = H5Tcopy(H5T_C_S1);
    H5Tset_size(str_type, value.size());
    hid_t attr_space = H5Screate(H5S_SCALAR);
    hid_t attr_id =
        H5Acreate2(loc_id, name.c_str(), str_type, attr_space, H5P_DEFAULT, H5P_DEFAULT);
    if (attr_id < 0) {
        H5Sclose(attr_space);
        H5Tclose(str_type);
        throw std::runtime_error("H5Acreate2 failed for string attr: " + name);
    }
    herr_t status = H5Awrite(attr_id, str_type, value.c_str());
    H5Aclose(attr_id);
    H5Sclose(attr_space);
    H5Tclose(str_type);
    if (status < 0)
        throw std::runtime_error("H5Awrite failed for string attr: " + name);
}

void write_dset(hid_t loc_id, const std::string& name, const std::vector<gf::Real>& data, int ndim,
                const hsize_t* dims) {
    // Remove existing dataset if present (overwrite mode)
    if (H5Lexists(loc_id, name.c_str(), H5P_DEFAULT) > 0) {
        H5Ldelete(loc_id, name.c_str(), H5P_DEFAULT);
    }
    hid_t space = H5Screate_simple(ndim, dims, nullptr);
    if (space < 0)
        throw std::runtime_error("H5Screate_simple failed for " + name);
    hid_t dset = H5Dcreate2(loc_id, name.c_str(), H5T_NATIVE_DOUBLE, space, H5P_DEFAULT,
                            H5P_DEFAULT, H5P_DEFAULT);
    if (dset < 0) {
        H5Sclose(space);
        throw std::runtime_error("H5Dcreate2 failed for " + name);
    }
    H5Dwrite(dset, gf::single_precision ? H5T_NATIVE_FLOAT : H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL,
             H5P_DEFAULT, data.data());
    H5Dclose(dset);
    H5Sclose(space);
}

}  // anonymous namespace

RestartWriter::RestartWriter(const std::string& output_dir, const std::string& source_direction,
                             int rank, int n_local_cell, int ngll, bool use_global_dof,
                             int n_rank_node)
    : file_id_(-1),
      n_elem_local_(n_local_cell),
      ngll_(ngll),
      source_direction_(source_direction),
      use_global_dof_(use_global_dof),
      /// Construct with known number of rank-local nodes.
      n_rank_node_(n_rank_node) {
    std::string restart_dir = output_dir + "/" + source_direction;
    filepath_ = restart_dir + "/restart_" + std::to_string(rank) + ".h5";

    // Create directory if needed
    mkdir(restart_dir.c_str(), 0755);

    // Create or truncate file
    file_id_ = H5Fcreate(filepath_.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (file_id_ < 0) {
        throw std::runtime_error("H5Fcreate failed: " + filepath_);
    }

    write_string_attr(file_id_, "source_direction", source_direction);
    write_scalar_attr(file_id_, "rank", H5T_NATIVE_INT, &rank);
    write_scalar_attr(file_id_, "ngll", H5T_NATIVE_INT, &ngll);
    int dof_flag = use_global_dof ? 1 : 0;
    write_scalar_attr(file_id_, "use_global_dof", H5T_NATIVE_INT, &dof_flag);
    if (use_global_dof) {
        write_scalar_attr(file_id_, "n_rank_node", H5T_NATIVE_INT, &n_rank_node);
    }
}

RestartWriter::~RestartWriter() {
    try {
        close();
    } catch (...) {
    }
}

void RestartWriter::write(int step, gf::Real time_s, const std::vector<gf::Real>& displacement,
                          const std::vector<gf::Real>& velocity,
                          const std::vector<gf::Real>& acceleration,
                          const std::vector<gf::Real>& pml_damping, const RankData* cpml_part) {
    if (file_id_ < 0) {
        throw std::runtime_error("RestartWriter: file not open");
    }

    // Update step and time attributes
    write_scalar_attr(file_id_, "step", H5T_NATIVE_INT, &step);
    write_scalar_attr(file_id_, "time_s", H5T_NATIVE_DOUBLE, &time_s);

    if (use_global_dof_) {
        // Global DOF: flat 1D arrays of [n_rank_node * 3] for state, [n_rank_node] for damping
        hsize_t dims_state[1] = {static_cast<hsize_t>(n_rank_node_ * 3)};
        hsize_t dims_damp[1] = {static_cast<hsize_t>(n_rank_node_)};
        write_dset(file_id_, "displacement", displacement, 1, dims_state);
        write_dset(file_id_, "velocity", velocity, 1, dims_state);
        write_dset(file_id_, "acceleration", acceleration, 1, dims_state);
        write_dset(file_id_, "pml_damping", pml_damping, 1, dims_damp);
    } else {
        // Element-local: 5D/4D arrays [n_elem, NGLL, NGLL, NGLL, 3]
        hsize_t dims4[4] = {static_cast<hsize_t>(n_elem_local_), static_cast<hsize_t>(ngll_),
                            static_cast<hsize_t>(ngll_), static_cast<hsize_t>(ngll_)};
        hsize_t dims4_3[5] = {static_cast<hsize_t>(n_elem_local_), static_cast<hsize_t>(ngll_),
                              static_cast<hsize_t>(ngll_), static_cast<hsize_t>(ngll_), 3};

        write_dset(file_id_, "displacement", displacement, 5, dims4_3);
        write_dset(file_id_, "velocity", velocity, 5, dims4_3);
        write_dset(file_id_, "acceleration", acceleration, 5, dims4_3);
        write_dset(file_id_, "pml_damping", pml_damping, 4, dims4);
    }

    // --- C-PML runtime state (only when present) ---
    if (cpml_part && cpml_part->has_cpml) {
        hsize_t n_total_pml = cpml_part->pml_displ_old.size();
        hsize_t dims_disp[1] = {n_total_pml};
        hsize_t dims_dmem[1] = {cpml_part->rmemory_displ.size()};
        hsize_t dims_smem[1] = {cpml_part->rmemory_strain.size()};

        write_dset(file_id_, "pml_displ_old", cpml_part->pml_displ_old, 1, dims_disp);
        write_dset(file_id_, "pml_displ_new", cpml_part->pml_displ_new, 1, dims_disp);
        write_dset(file_id_, "rmemory_displ", cpml_part->rmemory_displ, 1, dims_dmem);
        write_dset(file_id_, "rmemory_strain", cpml_part->rmemory_strain, 1, dims_smem);
    }

    // --- SLS attenuation runtime state (only when present) ---
    if (cpml_part && cpml_part->has_attenuation) {
        hsize_t dims_rmem[1] = {cpml_part->rmemory_sls.size()};
        hsize_t dims_strain[1] = {cpml_part->strain_old.size()};
        write_dset(file_id_, "rmemory_sls", cpml_part->rmemory_sls, 1, dims_rmem);
        write_dset(file_id_, "sls_strain_old", cpml_part->strain_old, 1, dims_strain);
    }
}

/// Close the restart resource.
void RestartWriter::close() {
    if (file_id_ >= 0) {
        H5Fclose(file_id_);
        file_id_ = -1;
    }
}

RestartState read_restart(const std::string& output_dir, const std::string& source_direction,
                          int rank) {
    std::string filepath =
        output_dir + "/" + source_direction + "/restart_" + std::to_string(rank) + ".h5";

    hid_t fid = H5Fopen(filepath.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (fid < 0) {
        throw std::runtime_error("read_restart: cannot open " + filepath);
    }

    RestartState state;

    // Read attributes
    hid_t attr;
    attr = H5Aopen(fid, "step", H5P_DEFAULT);
    if (attr >= 0) {
        H5Aread(attr, H5T_NATIVE_INT, &state.step);
        H5Aclose(attr);
    }
    attr = H5Aopen(fid, "time_s", H5P_DEFAULT);
    if (attr >= 0) {
        H5Aread(attr, H5T_NATIVE_DOUBLE, &state.time_s);
        H5Aclose(attr);
    }

    // Read format attributes
    state.use_global_dof = false;
    int dof_flag = 0;
    attr = H5Aopen(fid, "use_global_dof", H5P_DEFAULT);
    if (attr >= 0) {
        H5Aread(attr, H5T_NATIVE_INT, &dof_flag);
        H5Aclose(attr);
        state.use_global_dof = (dof_flag != 0);
    }
    if (state.use_global_dof) {
        attr = H5Aopen(fid, "n_rank_node", H5P_DEFAULT);
        if (attr >= 0) {
            H5Aread(attr, H5T_NATIVE_INT, &state.n_rank_node);
            H5Aclose(attr);
        }
    }

    // Helper lambda to read a dataset
    auto read_dset = [&](const std::string& name, std::vector<gf::Real>& out) {
        hid_t dset = H5Dopen2(fid, name.c_str(), H5P_DEFAULT);
        if (dset < 0)
            return;
        hid_t space = H5Dget_space(dset);
        hssize_t nel = H5Sget_select_npoints(space);
        out.resize(static_cast<size_t>(nel));
        H5Dread(dset, gf::single_precision ? H5T_NATIVE_FLOAT : H5T_NATIVE_DOUBLE, H5S_ALL,
                H5S_ALL, H5P_DEFAULT, out.data());
        H5Dclose(dset);
        H5Sclose(space);
    };

    read_dset("displacement", state.displacement);
    read_dset("velocity", state.velocity);
    read_dset("acceleration", state.acceleration);
    read_dset("pml_damping", state.pml_damping);

    // --- C-PML runtime state ---
    read_dset("pml_displ_old", state.pml_displ_old);
    read_dset("pml_displ_new", state.pml_displ_new);
    read_dset("rmemory_displ", state.rmemory_displ);
    read_dset("rmemory_strain", state.rmemory_strain);
    const bool has_any_cpml = !state.pml_displ_old.empty() || !state.pml_displ_new.empty() ||
                              !state.rmemory_displ.empty() || !state.rmemory_strain.empty();
    const bool has_all_cpml = !state.pml_displ_old.empty() && !state.pml_displ_new.empty() &&
                              !state.rmemory_displ.empty() && !state.rmemory_strain.empty();
    if (has_any_cpml && !has_all_cpml) {
        H5Fclose(fid);
        throw std::runtime_error("read_restart: incompatible C-PML restart (incomplete state)");
    }
    state.has_cpml = has_all_cpml;

    // --- SLS attenuation runtime state ---
    read_dset("rmemory_sls", state.rmemory_sls);
    read_dset("sls_strain_old", state.sls_strain_old);
    state.has_attenuation = !state.rmemory_sls.empty();
    if (state.has_attenuation && state.sls_strain_old.empty()) {
        H5Fclose(fid);
        throw std::runtime_error(
            "read_restart: incompatible finite-Q restart (missing sls_strain_old)");
    }

    H5Fclose(fid);
    return state;
}

}  // namespace gf
