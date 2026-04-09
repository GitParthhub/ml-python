import nltk
sentence="The quick brown fox jumps over the lazy dog."
tokens=nltk.word_tokenize(sentence)
pos_tags=nltk.pos_tag(tokens)
grammar="NP: {<DT> ? <JJ>* <NN>}"
chunk_parser=nltk.RegexpParser(grammar)
chunk_tree=chunk_parser.parse(pos_tags)
print(chunk_tree)
chunk_tree.draw()