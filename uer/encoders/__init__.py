from uer.encoders.transformer_encoder import TransformerEncoder
from uer.encoders.rnn_encoder import RnnEncoder
from uer.encoders.rnn_encoder import LstmEncoder
from uer.encoders.rnn_encoder import GruEncoder
from uer.encoders.rnn_encoder import BirnnEncoder
from uer.encoders.rnn_encoder import BilstmEncoder
from uer.encoders.rnn_encoder import BigruEncoder
from uer.encoders.cnn_encoder import GatedcnnEncoder
from uer.encoders.diff_transformer_encoder import DiffTransformerEncoder
from uer.encoders.linear_transformer_encoder import LinearTransformerEncoder
from uer.encoders.linear_diff_transformer_encoder import LinearDiffTransformerEncoder
# from uer.encoders.custom_transformer_encoder import CustomTransformerEncoder
from uer.encoders.transformer_encoder import TransformerEncoder
# from uer.encoders.enhanced_diff_transformer_encoder import EnhancedDiffTransformerEncoder
from uer.encoders.textcnn_encoder import TextcnnEncoder


# str2encoder = {"transformer": TransformerEncoder, "rnn": RnnEncoder, "lstm": LstmEncoder,
#                "gru": GruEncoder, "birnn": BirnnEncoder, "bilstm": BilstmEncoder, "bigru": BigruEncoder,
#                "gatedcnn": GatedcnnEncoder, "diff_transformer": DiffTransformerEncoder, "custom_transformer": CustomTransformerEncoder,
#                "enhanced_diff_transformer": EnhancedDiffTransformerEncoder}

# __all__ = ["TransformerEncoder", "RnnEncoder", "LstmEncoder", "GruEncoder", "BirnnEncoder",
#            "BilstmEncoder", "BigruEncoder", "GatedcnnEncoder", "DiffTransformerEncoder", "CustomTransformerEncoder", "EnhancedDiffTransformerEncoder", "str2encoder"]

str2encoder = {"transformer": TransformerEncoder, "rnn": RnnEncoder, "lstm": LstmEncoder,
               "gru": GruEncoder, "birnn": BirnnEncoder, "bilstm": BilstmEncoder, "bigru": BigruEncoder,
               "gatedcnn": GatedcnnEncoder, "diff_transformer": DiffTransformerEncoder,
               "linear_transformer": LinearTransformerEncoder, "linear_diff_transformer": LinearDiffTransformerEncoder,
               "textcnn": TextcnnEncoder}

__all__ = ["TransformerEncoder", "RnnEncoder", "LstmEncoder", "GruEncoder", "BirnnEncoder",
           "BilstmEncoder", "BigruEncoder", "GatedcnnEncoder", "DiffTransformerEncoder",
           "LinearTransformerEncoder", "LinearDiffTransformerEncoder", "TextcnnEncoder", "str2encoder"]
