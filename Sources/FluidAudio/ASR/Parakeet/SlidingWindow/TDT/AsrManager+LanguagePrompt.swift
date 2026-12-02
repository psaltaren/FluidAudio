@preconcurrency import CoreML
import Foundation

/// Language prompt for models that choose their written standard after the encoder, such as
/// Klang's Pianissimo for Norwegian (Bokmål 103, Nynorsk 104). Such an encoder has a second
/// output, `encoder_states`; `Prompt.mlmodelc` takes it with a `prompt_index` and returns the
/// `encoder` the decoder reads. Without a prompt the encoder's own `encoder` output is used, as
/// for every other model.
public struct AsrLanguagePrompt: @unchecked Sendable {
    public static let fileName = "Prompt.mlmodelc"
    public let model: MLModel
    public let index: Int32

    public init(model: MLModel, index: Int32) {
        self.model = model
        self.index = index
    }

    /// The prompt model in a model folder, or nil when the folder has none.
    public static func loadModel(from directory: URL, computeUnits: MLComputeUnits = .cpuAndNeuralEngine) throws -> MLModel? {
        let url = directory.appendingPathComponent(fileName)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        return try MLModel(contentsOf: url, configuration: config)
    }

    /// The prompted encoder output, from an encoder output that has `encoder_states`.
    func apply(to encoderOutput: MLFeatureProvider, options: MLPredictionOptions) async throws -> MLMultiArray {
        guard let states = encoderOutput.featureValue(for: "encoder_states")?.multiArrayValue else {
            throw ASRError.processingFailed("Language prompt needs an encoder with an encoder_states output")
        }
        let index = try MLMultiArray(shape: [1], dataType: .int32)
        index[0] = NSNumber(value: self.index)
        let input = try MLDictionaryFeatureProvider(dictionary: [
            "encoder_states": MLFeatureValue(multiArray: states),
            "prompt_index": MLFeatureValue(multiArray: index),
        ])
        let output = try await model.compatPrediction(from: input, options: options)
        guard let encoder = output.featureValue(for: "encoder")?.multiArrayValue else {
            throw ASRError.processingFailed("Language prompt returned no encoder output")
        }
        return encoder
    }
}

extension AsrManager {
    /// Sets the written-standard prompt used for every window from now on; nil turns it off.
    public func setLanguagePrompt(_ prompt: AsrLanguagePrompt?) {
        languagePrompt = prompt
    }
}
