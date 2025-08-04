#pragma once

#include "chessmodelbinpack.h"

#include <thread>

namespace model {

struct SeraphinaPSQTModel : ChessModelBinpack {
    int          threads = std::thread::hardware_concurrency();
    SparseInput* in1;
    SparseInput* in2;
    SparseInput* psqt1;
    SparseInput* psqt2;

    const float  sigmoid_scale = 1.0 / 400.0;
    const float  quant_one     = 127.0;
    const float  quant_two     = 64.0;

    const size_t n_features    = 32 * 12 * 64;
    const size_t n_l1          = 16;
    const size_t n_l2          = 32;
    const size_t n_out         = 1;

    float        start_lambda;
    float        end_lambda;

    SeraphinaPSQTModel(int                                          n_ft,
                       float                                        start_lambda,
                       float                                        end_lambda,
                       int                                          save_rate)
        : ChessModelBinpack(start_lambda, end_lambda) {

        in1                    = add<SparseInput>(n_features, 32);
        in2                    = add<SparseInput>(n_features, 32);
        psqt1                  = add<SparseInput>(n_features, 32);
        psqt2                  = add<SparseInput>(n_features, 32);

        auto ft                = add<FeatureTransformer>(in1, in2, n_ft);
        auto fta               = add<ClippedRelu>(ft);
        ft->ft_regularization  = 1.0 / 16384.0 / 4194304.0;
        fta->max               = 127.0;

        auto        l1         = add<Affine>(fta, n_l1);
        auto        l1a        = add<ClippedRelu>(l1);

        auto        l2         = add<Affine>(l1a, n_l2);
        auto        l2a        = add<ClippedRelu>(l2);

        auto        pos_eval   = add<Affine>(l2a, n_out);

        auto        psqt_ft    = add<FeatureTransformer>(psqt1, psqt2, 1);
        auto        psqt_sp    = add<Split>(psqt_ft, std::vector<size_t> {1});
        auto        pc_eval = add<WeightedSum>(&psqt_sp->heads[0], &psqt_sp->heads[1], 0.5, -0.5);

        auto        cp_eval  = add<WeightedSum>(pos_eval, pc_eval, 1, 1);
        auto        sigmoid  = add<Sigmoid>(cp_eval, sigmoid_scale * 600);

        constexpr float piece_val[6] = {208, 781, 825, 1276, 2538, 0};

        for (int kingsq = 0; kingsq < 64; ++kingsq) {
            for (int sq = 0; sq < 64; ++sq) {
                for (int pc = 0; pc < 12; ++pc) {
                    binpack::chess::Piece piece = binpack::chess::Piece::fromId(pc);
                    int piece_type  = static_cast<int>(piece.type());
                    int piece_color = static_cast<int>(piece.color());
                    if (piece_type < 6) {
                        int backend_idx = (piece_color == 0 ? 0 : 6) + piece_type;
                        int idx = index(sq, piece, kingsq, piece_color == 0 ? chess::WHITE : chess::BLACK);
                        float val = (piece_color == 0 ? 1.0f : -1.0f) * piece_val[piece_type] / 600.0f;
                        psqt_ft->weights.values(0, idx) = val;
                    }
                }
            }
        }

        psqt_ft->weights.values >> data::GPU;

        const float hidden_max = 127.0 / quant_two;
        add_optimizer(AdamWarmup({{OptimizerEntry {&ft->weights}},
                                  {OptimizerEntry {&ft->bias}},
                                  {OptimizerEntry {&l1->weights}.clamp(-hidden_max, hidden_max)},
                                  {OptimizerEntry {&l1->bias}},
                                  {OptimizerEntry {&l2->weights}.clamp(-hidden_max, hidden_max)},
                                  {OptimizerEntry {&l2->bias}},
                                  {OptimizerEntry {&pos_eval->weights}},
                                  {OptimizerEntry {&pos_eval->bias}},
                                  {OptimizerEntry {&psqt_ft->weights}}},
                                 0.95,
                                 0.999,
                                 1e-8,
                                 5 * 16384));

        set_save_frequency(save_rate);
        add_quantization(Quantizer {
            "quant",
            (size_t)save_rate,
            QuantizerEntry<int16_t>(&ft->weights.values, quant_one, true),
            QuantizerEntry<int16_t>(&ft->bias.values, quant_one),
            QuantizerEntry<int8_t>(&l1->weights.values, quant_two),
            QuantizerEntry<int32_t>(&l1->bias.values, quant_one * quant_two),
            QuantizerEntry<int8_t>(&l2->weights.values, quant_two),
            QuantizerEntry<int32_t>(&l2->bias.values, quant_one * quant_two),
            QuantizerEntry<int8_t>(&pos_eval->weights.values, 600 / quant_two),
            QuantizerEntry<int32_t>(&pos_eval->bias.values, 600 * quant_one),
            QuantizerEntry<int32_t>(&psqt_ft->weights.values, 600 * quant_two),
        });
    }

    static inline int king_square_index(int relative_king_square) {
        constexpr int indices[chess::N_SQUARES] {
            -1, -1, -1, -1, 31, 30, 29, 28,
            -1, -1, -1, -1, 27, 26, 25, 24,
            -1, -1, -1, -1, 23, 22, 21, 20,
            -1, -1, -1, -1, 19, 18, 17, 16,
            -1, -1, -1, -1, 15, 14, 13, 12,
            -1, -1, -1, -1, 11, 10, 9, 8,
            -1, -1, -1, -1, 7, 6, 5, 4,
            -1, -1, -1, -1, 3, 2, 1, 0,
        };

        return indices[relative_king_square];
    }

    static inline int index(chess::Square piece_square,
                           binpack::chess::Piece  piece,
                           chess::Square king_square,
                           chess::Color  view) {

        const std::uint8_t piece_type      = static_cast<uint8_t>(piece.type());
        const std::uint8_t piece_color     = static_cast<uint8_t>(piece.color());

        piece_square ^= 56;
        king_square ^= 56;

        const int oP  = piece_type + 6 * (piece_color != view);
        const int oK  = (7 * !(king_square & 4)) ^ (56 * view) ^ king_square;
        const int oSq = (7 * !(king_square & 4)) ^ (56 * view) ^ piece_square;

        return king_square_index(oK) * 12 * 64 + oP * 64 + oSq;
    }

    void setup_inputs_and_outputs(binpackloader::DataSet& positions) {
        in1->sparse_output.clear();
        in2->sparse_output.clear();

        auto& target = m_loss->target;

#pragma omp parallel for schedule(static, 64) num_threads(threads)
        for (int b = 0; b < positions.size(); b++) {
            const auto pos = positions[b].pos;
            // fill in the inputs and target values

            const auto wKingSq = pos.kingSquare(binpack::chess::Color::White);
            const auto bKingSq = pos.kingSquare(binpack::chess::Color::Black);

            const auto pieces  = pos.piecesBB();

            for (auto sq : pieces) {
                const auto piece                 = pos.pieceAt(sq);

                auto       piece_index_white_pov = index(static_cast<int>(sq),
                                                   piece,
                                                   static_cast<int>(wKingSq),
                                                   static_cast<bool>(binpack::chess::Color::White));
                auto       piece_index_black_pov = index(static_cast<int>(sq),
                                                   piece,
                                                   static_cast<int>(bKingSq),
                                                   static_cast<bool>(binpack::chess::Color::Black));

                if (pos.sideToMove() == binpack::chess::Color::White) {
                    in1->sparse_output.set(b, piece_index_white_pov);
                    in2->sparse_output.set(b, piece_index_black_pov);
                } else {
                    in2->sparse_output.set(b, piece_index_white_pov);
                    in1->sparse_output.set(b, piece_index_black_pov);
                }
            }

            float p_value  = positions[b].score;
            float w_value  = positions[b].result;

            float p_target = 1 / (1 + expf(-p_value * sigmoid_scale));
            float w_target = (w_value + 1) / 2.0f;

            float actual_lambda =
                start_lambda + (end_lambda - start_lambda) * (current_epoch / max_epochs);

            target(b) = (actual_lambda * p_target + (1.0f - actual_lambda) * w_target) / 1.0f;
        }
    }

    void setup_inputs_and_outputs(binpackloader::DataEntry& entry) {
        in1->sparse_output.clear();
        in2->sparse_output.clear();

        auto&      target = m_loss->target;

        const auto pos    = entry.pos;
        // fill in the inputs and target values

        const auto wKingSq = pos.kingSquare(binpack::chess::Color::White);
        const auto bKingSq = pos.kingSquare(binpack::chess::Color::Black);

        const auto pieces  = pos.piecesBB();

        for (auto sq : pieces) {
            const auto piece                 = pos.pieceAt(sq);

            auto       piece_index_white_pov = index(static_cast<int>(sq),
                                               piece,
                                               static_cast<int>(wKingSq),
                                               static_cast<bool>(binpack::chess::Color::White));
            auto       piece_index_black_pov = index(static_cast<int>(sq),
                                               piece,
                                               static_cast<int>(bKingSq),
                                               static_cast<bool>(binpack::chess::Color::Black));

            if (pos.sideToMove() == binpack::chess::Color::White) {
                in1->sparse_output.set(0, piece_index_white_pov);
                in2->sparse_output.set(0, piece_index_black_pov);
            } else {
                in2->sparse_output.set(0, piece_index_white_pov);
                in1->sparse_output.set(0, piece_index_black_pov);
            }
        }
    }
};

}