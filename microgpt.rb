rand(42)
input = File.read('input.txt')
docs = input.lines.map(&:chomp).shuffle

class Tokenizer
  def initialize(text)
    @uniq_chars = text.to_set
    @bos = text.length
  end

  def vocab_size
    @uniq_chars.length + 1 # 1 for bos
  end
end

class Value
  attr_reader :children, :local_grads, :grad

  def initialize(data, children = [], local_grads = [])
    @data = data
    @grad = 0
    @children = children
    @local_grads = local_grads
  end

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

  def exp
    Value.new(Math.exp(@data), [self], [Math.exp(@data)])
  end

  def relu
    Value.new([0, @data].max, [self], @data.positive? ? 1.0 : 0.0)
  end

  def backpropagation
    topo = []
    visited = Set.new
    topological_order = lambda do |value|
      visited.add(value) unless visited.include?(value)
      value.children do |child|
        topological_order(child)
      end
    end

    topological_order(self)
    @grad += 1
    topo.reversed.each do |value|
      value.children.zip(value.local_grads) do |child, local_grad|
        child.grad += local_grad * value.grad
      end
    end
  end
end
