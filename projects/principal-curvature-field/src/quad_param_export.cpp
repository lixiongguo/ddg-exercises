// Headless quad-parameterization exporter.
//
// Runs one of the global-field solvers on a triangle mesh and writes the
// resulting seamless parameterization (three corner UVs per triangle) as JSON,
// so the browser quad viewer can draw the induced integer grid without keeping
// a native window open.
//
//   quad_param_export <input.obj> <miq|quadcover|geogram> <output.json>
//
// The corner UVs are scaled by the same rule as quad_test: one grid unit equals
// one average input edge, which keeps quad size comparable across solvers.

#include "MIQQuad.h"
#include "Mesh.h"
#include "QuadCover.h"
#include "geogram_quadcover.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

struct Triangles {
    std::vector<std::array<double, 3>> positions;
    std::vector<std::array<int, 3>> faces;
    std::vector<double> flatPositions;
    std::vector<int> flatFaces;
};

Triangles collectTriangles(const Mesh& mesh) {
    Triangles out;
    out.positions.resize(mesh.vertices.size());
    out.flatPositions.resize(mesh.vertices.size() * 3);
    for (const Vertex& vertex : mesh.vertices) {
        const Eigen::Vector3d& p = vertex.position;
        out.positions[vertex.index] = {p.x(), p.y(), p.z()};
        out.flatPositions[vertex.index * 3] = p.x();
        out.flatPositions[vertex.index * 3 + 1] = p.y();
        out.flatPositions[vertex.index * 3 + 2] = p.z();
    }
    for (const Face& face : mesh.faces) {
        if (face.isBoundary()) continue;
        const int a = face.he->vertex->index;
        const int b = face.he->next->vertex->index;
        const int c = face.he->next->next->vertex->index;
        out.faces.push_back({a, b, c});
        out.flatFaces.push_back(a);
        out.flatFaces.push_back(b);
        out.flatFaces.push_back(c);
    }
    return out;
}

// MIQ stores a face-major 6-wide matrix; copy it into the flat corner layout.
std::vector<double> cornerUVFromMatrix(const Eigen::MatrixXd& cornerUV) {
    std::vector<double> flat(static_cast<size_t>(cornerUV.rows()) * 6,
                             std::numeric_limits<double>::quiet_NaN());
    if (cornerUV.cols() < 6) return flat;
    for (Eigen::Index face = 0; face < cornerUV.rows(); ++face) {
        for (int k = 0; k < 6; ++k) {
            flat[static_cast<size_t>(face) * 6 + static_cast<size_t>(k)] = cornerUV(face, k);
        }
    }
    return flat;
}

// QuadCover keeps per-vertex UV; expand to per-corner.
std::vector<double> cornerUVFromVertexUV(const Eigen::MatrixXd& uv,
                                         const std::vector<std::array<int, 3>>& faces) {
    std::vector<double> cornerUV(faces.size() * 6, std::numeric_limits<double>::quiet_NaN());
    if (uv.cols() < 2) return cornerUV;
    for (size_t face = 0; face < faces.size(); ++face) {
        for (size_t corner = 0; corner < 3; ++corner) {
            const int vertex = faces[face][corner];
            if (vertex < 0 || vertex >= static_cast<int>(uv.rows())) continue;
            cornerUV[face * 6 + corner * 2] = uv(vertex, 0);
            cornerUV[face * 6 + corner * 2 + 1] = uv(vertex, 1);
        }
    }
    return cornerUV;
}

// One grid unit == one average input edge.
void normalizeGridUV(const Triangles& mesh, std::vector<double>& cornerUV) {
    if (cornerUV.size() < mesh.faces.size() * 6) return;
    double worldSum = 0.0;
    double uvSum = 0.0;
    int worldCount = 0;
    int uvCount = 0;
    for (size_t face = 0; face < mesh.faces.size(); ++face) {
        for (int edge = 0; edge < 3; ++edge) {
            const size_t a = static_cast<size_t>(edge);
            const size_t b = static_cast<size_t>((edge + 1) % 3);
            const std::array<double, 3>& pa = mesh.positions[mesh.faces[face][a]];
            const std::array<double, 3>& pb = mesh.positions[mesh.faces[face][b]];
            const double dx = pb[0] - pa[0];
            const double dy = pb[1] - pa[1];
            const double dz = pb[2] - pa[2];
            worldSum += std::sqrt(dx * dx + dy * dy + dz * dz);
            ++worldCount;

            const double ua = cornerUV[face * 6 + a * 2];
            const double va = cornerUV[face * 6 + a * 2 + 1];
            const double ub = cornerUV[face * 6 + b * 2];
            const double vb = cornerUV[face * 6 + b * 2 + 1];
            if (!std::isfinite(ua) || !std::isfinite(va) ||
                !std::isfinite(ub) || !std::isfinite(vb)) {
                continue;
            }
            uvSum += std::hypot(ub - ua, vb - va);
            ++uvCount;
        }
    }
    if (worldCount == 0 || uvCount == 0) return;
    const double world = worldSum / worldCount;
    const double uv = uvSum / uvCount;
    if (!(world > 1e-12) || !(uv > 1e-12)) return;
    const double factor = world / uv;
    for (double& value : cornerUV) {
        if (std::isfinite(value)) value *= factor;
    }
}

void writeNumber(std::ostream& out, double value) {
    if (std::isfinite(value)) {
        out << value;
    } else {
        out << "null";
    }
}

bool writeJson(const std::string& path, const std::string& model, const std::string& algo,
               const Triangles& mesh, const std::vector<double>& cornerUV) {
    std::ofstream out(path);
    if (!out.is_open()) {
        std::cerr << "无法写入 " << path << std::endl;
        return false;
    }
    out << std::setprecision(9);

    size_t validFaces = 0;
    for (size_t face = 0; face < mesh.faces.size(); ++face) {
        bool ok = true;
        for (int k = 0; k < 6; ++k) {
            if (!std::isfinite(cornerUV[face * 6 + static_cast<size_t>(k)])) ok = false;
        }
        if (ok) ++validFaces;
    }

    out << "{\n";
    out << "  \"model\": \"" << model << "\",\n";
    out << "  \"algo\": \"" << algo << "\",\n";
    out << "  \"faceCount\": " << validFaces << ",\n";

    out << "  \"positions\": [";
    for (size_t i = 0; i < mesh.flatPositions.size(); ++i) {
        if (i) out << ",";
        writeNumber(out, mesh.flatPositions[i]);
    }
    out << "],\n";

    out << "  \"faces\": [";
    bool firstFaceJson = true;
    for (size_t face = 0; face < mesh.faces.size(); ++face) {
        bool ok = true;
        for (int k = 0; k < 6; ++k) {
            if (!std::isfinite(cornerUV[face * 6 + static_cast<size_t>(k)])) ok = false;
        }
        if (!ok) continue;
        if (!firstFaceJson) out << ",";
        firstFaceJson = false;
        out << "[" << mesh.faces[face][0] << "," << mesh.faces[face][1] << "," << mesh.faces[face][2] << "]";
    }
    out << "],\n";

    out << "  \"cornerUV\": [";
    bool firstFace = true;
    for (size_t face = 0; face < mesh.faces.size(); ++face) {
        bool ok = true;
        for (int k = 0; k < 6; ++k) {
            if (!std::isfinite(cornerUV[face * 6 + static_cast<size_t>(k)])) ok = false;
        }
        if (!ok) continue;
        if (!firstFace) out << ",";
        firstFace = false;
        out << "[";
        for (int k = 0; k < 6; ++k) {
            if (k) out << ",";
            writeNumber(out, cornerUV[face * 6 + static_cast<size_t>(k)]);
        }
        out << "]";
    }
    out << "]\n";
    out << "}\n";
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "用法: quad_param_export <input.obj> <miq|quadcover|geogram> <output.json>"
                  << std::endl;
        return 2;
    }
    const std::string input = argv[1];
    const std::string algo = argv[2];
    const std::string output = argv[3];
    const double scaling = argc > 4 ? std::atof(argv[4]) : 1.0;

    Mesh mesh;
    if (!mesh.read(input)) {
        std::cerr << "读取失败（只支持 OBJ）: " << input << std::endl;
        return 1;
    }
    const Triangles triangles = collectTriangles(mesh);
    if (triangles.faces.empty()) {
        std::cerr << "网格里没有内部三角面" << std::endl;
        return 1;
    }

    std::vector<double> cornerUV;
    std::string label;

    if (algo == "miq") {
        MIQQuad miq(mesh);
        miq.parameterize();
        cornerUV = cornerUVFromMatrix(miq.cornerUV());
        label = "MIQ";
    } else if (algo == "quadcover") {
        QuadCover cover(mesh);
        cover.parameterize();
        cornerUV = cornerUVFromVertexUV(cover.chartUV(), triangles.faces);
        label = "QuadCover";
    } else if (algo == "geogram") {
        const GeogramQuadCoverResult result = runGeogramQuadCover(
            triangles.flatPositions.data(),
            static_cast<int>(triangles.positions.size()),
            triangles.flatFaces.data(),
            static_cast<int>(triangles.faces.size()),
            scaling);
        if (!result.ok) {
            std::cerr << "Geogram PGP 失败: " << result.error << std::endl;
            return 1;
        }
        cornerUV = result.cornerUV;
        label = "Geogram PGP";
    } else {
        std::cerr << "未知算法: " << algo << std::endl;
        return 2;
    }

    if (cornerUV.empty()) {
        std::cerr << label << " 没有输出 UV" << std::endl;
        return 1;
    }
    // Geogram 的 PGP 输出本来就是整数网格单位（一个单位 ≈ 目标四边形边长），
    // 乘任意实数倍会破坏缝上的整数平移，所以不做归一化；MIQ / QuadCover 的 UV
    // 是世界尺度，按 quad_test 的规则缩放到平均边长。
    if (algo != "geogram") {
        normalizeGridUV(triangles, cornerUV);
    }

    if (!writeJson(output, input, label, triangles, cornerUV)) return 1;

    std::cout << label << ": " << triangles.faces.size() << " 面, "
              << triangles.positions.size() << " 顶点 -> " << output << std::endl;
    return 0;
}
