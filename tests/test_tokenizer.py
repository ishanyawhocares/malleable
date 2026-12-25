from malleable.tokenizer import CHARS, PAD_ID, VOCAB_SIZE, decode, encode


def test_roundtrip():
    text = "Q: Where does Bora Teith live? A: Stoumel."
    assert decode(encode(text)) == text


def test_pad_is_dropped_on_decode():
    assert decode([PAD_ID] + encode("hi")) == "hi"


def test_vocab_is_unique():
    assert len(set(CHARS)) == VOCAB_SIZE
