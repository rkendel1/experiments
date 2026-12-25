"""Derives src/laya.rs from production: import paths and the capability-descriptor method are the only changes."""
import re
s = open('/home/user/rkendel1/rust-ml-runtime/backends/onnx/src/laya.rs').read()
s = re.sub(r'use ml_runtime_\w+::', 'use crate::shim::', s).replace('DecisionModelCapabilities, ', '').replace('ModelDescription, ', '')
s = s.replace('ml_runtime_inference::', 'crate::shim::')
i, j = s.index('    fn describe(&self)'), s.index('    fn decide(&self'); s = s[:i] + s[j:]
open('src/laya.rs', 'w').write(s)
