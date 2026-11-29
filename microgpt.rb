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

class Value
  def initialize(data, children = [], local_grads = [])
    @data = data
    @grad = 0
    @children = children
    @local_grads = local_grads
  end

  private

  def +(other)
    other = Value.new(other) unless other.is_a?(Value)
    Value.new(@data + other.data, [self, other], [1, 1])
  end

  def *(other)
    other = Value.new(other) unless other.is_a?(Value)
    Value.new(@data * other.data, [self, other], [other.data, @data])
  end

  def **(other)
    other = Value.new(other) unless other.is_a?(Value)
    Value.new(@data**other.data, [self], [other * (data**(other - 1))])
  end

  def log
    Value.new(Math.log(@data), [self], [1 / @data])
  end
end
