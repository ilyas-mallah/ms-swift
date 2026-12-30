# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import os
import tempfile
import unittest
from transformers import Qwen2Config

from swift.arguments import ExportArguments


class TestExportArgs(unittest.TestCase):

    def test_qlora_checkpoint_does_not_request_quantization(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            Qwen2Config(architectures=['Qwen2ForCausalLM']).save_pretrained(tmp_dir)
            ckpt_dir = os.path.join(tmp_dir, 'checkpoint-1')
            os.makedirs(ckpt_dir)
            args = {
                'model': tmp_dir,
                'model_type': 'qwen2',
                'template': 'qwen2_5',
                'tuner_type': 'lora',
                'quant_method': 'bnb',
                'quant_bits': 4,
                'swift_version': '4.6.2',
            }
            with open(os.path.join(ckpt_dir, 'args.json'), 'w', encoding='utf-8') as f:
                json.dump(args, f)
            with open(os.path.join(ckpt_dir, 'adapter_config.json'), 'w', encoding='utf-8') as f:
                json.dump({'peft_type': 'LORA'}, f)

            merge_args = ExportArguments(adapters=[ckpt_dir], merge_lora=True)
            self.assertIsNone(merge_args.quant_method)
            self.assertTrue(merge_args.output_dir.endswith('checkpoint-1-merged'))

            quant_args = ExportArguments(adapters=[ckpt_dir], merge_lora=True, quant_method='bnb', quant_bits=8)
            self.assertEqual((quant_args.quant_method, quant_args.quant_bits), ('bnb', 8))


if __name__ == '__main__':
    unittest.main()
