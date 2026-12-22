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
  attr_reader :children, :data, :local_grads
  attr_accessor :grad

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
    Value.new([0, @data].max, [self], [@data.positive? ? 1.0 : 0.0])
  end

  def backwards
    topo = []
    visited = Set.new
    topological_order = lambda do |value|
      next unless visited.add?(value)

      value.children.each { |child| topological_order.call(child) }
      topo << value
    end

    topological_order.call(self)
    @grad = 1

    topo.reverse_each do |value|
      value.children.zip(value.local_grads) do |child, local_grad|
        child.grad += local_grad * value.grad
      end
    end
  end

  def inspect
    "Value(data=#{@data}, grad=#{grad})"
  end
end

a = Value.new(2.0)
b = Value.new(3.0)
c = a * b
L = c + a

L.backwards
p a
p b

def matrix(n_output_features, n_input_features, random:, standard_deviation: 0.8)
  Array.new(n_output_features) do
    Array.new(n_input_features) { Value.new(random.gauss(0.0, standard_deviation)) }
  end
end

class Model
  def initialize(tokenizer:, n_layer: 1, n_embed: 16, block_size: 16, n_head: 4)
    @n_layer = n_layer
    @n_embed = n_embed
    @block_size = block_size
    @n_head = n_head

    @head_dim = @n_embed / @n_head
    @wte = matrix(tokenizer, @n_embed) # token embedding table
    @wpe = matrix(@block_size, @n_embed) # position embedding table
    @lm_head = matrix(@vocab_size, @n_embed) # project hidden state to next token logits
  end
end
