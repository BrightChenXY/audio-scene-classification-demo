import os
import csv
import torch
from torch.utils.data import Dataset
import torchaudio
import random
import torchaudio.transforms as T
import soundfile as sf  # only in Windows

# -----------------------------------------------------------------------------
# DATASET IMPLEMENTATION NOTES
#
# - The dataset may return multiple features (e.g., waveform, spectrogram,
#   loudness estimate, embeddings, etc.).
#
# - All returned features must have consistent shapes within a batch.
#   Different feature types may have different shapes from each other, but the
#   *same* feature type must have the *same shape* across all samples in the batch.
#   (Example: if feature1 is a raw waveform, each feature 1 should be
#   padded/cropped to N samples.
#
# - If applying random transforms (noise, time-shift, gain, etc.), only do so
#   when `self.training_flag` is True to ensure evaluation is deterministic.
#
# REQUIREMENTS FOR EVALUATION:
# We will test you dataset. Ensure the following:
#   1) The label is the last returned item.
#      e.g. return feature1, feature2, label
#   2) All returned items are PyTorch tensors.
#   3) `self.class_names` contains the sorted unique class names.
#   4) Any augmentation or preprocessing happens inside the dataset, not in
#      external training/evaluation loops.
# -----------------------------------------------------------------------------


class LoadAudio(Dataset):
    def __init__(
        self, root_dir, meta_filename, audio_subdir, training_flag: bool = True
    ):
        """
        Args:
            root_dir (str): Dataset root directory.
            meta_filename (str): Metadata filename inside root_dir.
            audio_subdir (str): Audio subdirectory relative to root_dir.
            training_flag (bool): When True, random transforms may be applied
                                  inside __getitem__ for data augmentation.
        """

        # 1) Store the directories/paths.
        self.root_dir = root_dir
        # 2) Scan audio_subdir for candidate files.
        self.meta_filename = meta_filename
        self.audio_subdir = audio_subdir

        # meta_path = os.path.join(root_dir, "small_set_complete/", meta_filename)
        meta_path = os.path.join(root_dir, meta_filename)
        if not os.path.isfile(meta_path):
            raise FileNotFoundError(f"Metadata file not found: {meta_path}")
        # 3) Read metadata: filename + label string → keep only valid files.
        samples = []
        labels = []
        # Verify audio files exist and collect labels
        with open(meta_path, "r", newline="") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue

                # rel_path = "small_set_complete/" + parts[0]
                rel_path = parts[0]
                label_str = parts[1]
                full_path = os.path.join(root_dir, rel_path)
                # print("~~~~~~~~~", full_path)

                if not os.path.exists(full_path):
                    candidate = os.path.join(
                        root_dir,
                        "small_set_complete/",
                        audio_subdir,
                        os.path.basename(rel_path),
                    )
                    if os.path.exists(candidate):
                        full_path = candidate

                if os.path.exists(full_path):
                    samples.append((full_path, label_str))
                    labels.append(label_str)
        # print("samples:", len(samples), "samples")
        if len(samples) == 0:
            raise RuntimeError("No valid audio files found in the dataset.")

        class_names = sorted(set(labels))
        label_to_idx = {label: idx for idx, label in enumerate(class_names)}

        # 4) Construct `self.class_names` (sorted unique labels) and then
        #    `self.label_to_idx` (class_name → integer index).
        # 5) Store samples as list of (filepath, label_string).
        self.samples = samples
        self.class_names = class_names
        self.label_to_idx = label_to_idx
        self.num_classes = len(class_names)

        self.training_flag = training_flag
        # self.samples = [None] * 300  # list of (filepath, label_string), change this
        # self.num_classes = 15  # placeholder
        # self.class_names = ["placeholder"] * self.num_classes
        # self.label_to_idx = {}  # fill as {class_name: index}

        # Temporary placeholder waveform size; remove when real loading implemented.
        # self.waveform_shape = (1, 441000)  # ~10 seconds at ~44.1kHz
        self.mel_transform = T.MelSpectrogram(
            sample_rate=44100,
            n_fft=2048,
            hop_length=512,
            n_mels=128,
        )
        self.amplitude_to_db = T.AmplitudeToDB()

        # Data augmentation transforms can be defined here if needed.
        self.spec_aug = torch.nn.Sequential(
            T.TimeMasking(time_mask_param=15),
            T.FrequencyMasking(freq_mask_param=25),
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Steps to implement:
        #   1) filepath, label_str = self.samples[idx]
        #   2) waveform, sr = torchaudio.load(filepath)
        #   3) If self.training_flag is True, apply augmentations here
        #   4) Ensure waveform shape is consistent (crop/pad if necessary)
        #   5) label_idx = self.label_to_idx[label_str]
        #   6) Return (feature(s), label_idx) with the label as the final item.

        filepath, label_str = self.samples[idx]
        # print("Loading file:", filepath)
        try:
            waveform, sr = torchaudio.load(filepath)
        except Exception:
            data, sr = sf.read(filepath)
            waveform = torch.tensor(data, dtype=torch.float32).unsqueeze(0)

        # convert to mono if needed
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)  # [1, samples]

        # data augmentation
        # if self.training_flag:
        #     # random time-shift (circular)
        #     if random.random() < 0.5:
        #         shift = random.randint(
        #             -int(0.1 * waveform.shape[1]), int(0.1 * waveform.shape[1])
        #         )
        #         if shift != 0:
        #             waveform = torch.roll(waveform, shifts=shift, dims=1)
        #     # random gain
        #     if random.random() < 0.3:
        #         gain = random.uniform(0.8, 1.2)
        #         waveform = waveform * gain

        # Placeholder output for now
        # dummy_waveform = torch.randn(self.waveform_shape)

        # label = torch.randint(0, self.num_classes, (1,)).item()
        label = torch.tensor(self.label_to_idx[label_str], dtype=torch.long)
        print("waveform shape:", waveform.shape)
        print(waveform)

        mel = self.mel_transform(waveform)
        mel = self.amplitude_to_db(mel)

        print("mel shape:", mel.shape)
        print(mel)

        if self.training_flag:
            mel = self.spec_aug(mel)

        return mel, label
