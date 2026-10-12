"""Batch-decode ML-Agents observation floats with the pinned protobuf 3.20 runtime.

Only the packed ObservationProto.FloatData.data field changes. Wire format,
protobuf version, scalar decoding, training values, and other fields stay identical.
"""
import struct
from importlib.metadata import version


def enable():
    from google.protobuf.descriptor import FieldDescriptor
    from google.protobuf.internal import api_implementation, decoder, type_checkers
    from google.protobuf.message import DecodeError
    if version("protobuf") != "3.20.3" or api_implementation.Type() != "python":
        return False
    original = type_checkers.TYPE_TO_DECODER[FieldDescriptor.TYPE_FLOAT]
    if getattr(original, "_project_observation_decoder", False): return True

    def make(field_number, is_repeated, is_packed, key, new_default, clear_if_default=False):
        if not is_packed or key.full_name != "communicator_objects.ObservationProto.FloatData.data":
            return original(field_number, is_repeated, is_packed, key, new_default, clear_if_default)

        def parse(buffer, pos, end, message, fields):
            length, pos = decoder._DecodeVarint(buffer, pos)
            finish = pos + length
            if finish > end or length % 4:
                raise DecodeError("Truncated packed observation floats")
            values = fields.get(key)
            if values is None: values = fields.setdefault(key, new_default(message))
            # IEEE little-endian float32, using the container's supported bulk merge.
            values.MergeFrom(struct.unpack_from(f"<{length // 4}f", buffer, pos))
            return finish
        return parse

    make._project_observation_decoder = True
    type_checkers.TYPE_TO_DECODER[FieldDescriptor.TYPE_FLOAT] = make
    return True
