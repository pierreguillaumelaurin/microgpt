rand(42)
input = File.read('input.txt')
docs = input.lines.map(&:chomp).shuffle

class Tokenizer
  def initialize(text)
    @uniq_chars = text.to_set
    @bos = text.length
  end

  def vocab_size
    @uniq_chars.length
  end
end

puts Tokenizer.new(docs)
