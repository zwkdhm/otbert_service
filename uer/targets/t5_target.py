from uer.decoders import *
from uer.layers import *
from uer.targets import *
from uer.utils.constants import PAD_ID


class T5Target(LmTarget):
    """
    """

    def __init__(self, args, vocab_size):
        super(T5Target, self).__init__(args, vocab_size)

        self.embedding = str2embedding[args.tgt_embedding](args, vocab_size)

        self.decoder = str2decoder[args.decoder](args)

    def forward(self, memory_bank, tgt):
        """
        Args:
            memory_bank: [batch_size x seq_length x hidden_size]
            tgt: [batch_size x seq_length]

        Returns:
            loss: Language modeling loss.
            correct: Number of words that are predicted correctly.
            denominator: Number of predicted words.
        """
        tgt_in, tgt_out, src = tgt
        seg = (tgt_in != PAD_ID).long()
        seg = seg * 1 + (tgt_in == PAD_ID).long() * PAD_ID
        emb = self.embedding(tgt_in, seg)

        hidden = self.decoder(memory_bank, emb, (src,))

        # Language modeling (LM) with full softmax prediction.
        loss, correct, denominator = self.lm(hidden, tgt_out)

        return loss, correct, denominator
