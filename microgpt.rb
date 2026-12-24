input = File.read('input.txt')
docs = input.lines.map(&:chomp).shuffle

class Tokenizer
  def initialize(text)
    @uniq_chars = text.chars.to_set
    @bos = @uniq_chars.length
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

  def -(other)
    self + (other * -1)
  end

  def /(other)
    self * (other**-1)
  end

  def **(other)
    Value.new(@data**other, [self], [other * (@data**(other - 1))])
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

  def coerce(other)
    [Value.new(other), self]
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

Layer = Data.define(
  :attn_wq,
  :attn_wk,
  :attn_wv,
  :attn_wo,
  :mlp_fc1,
  :mlp_fc2
)

class Model
  def initialize(tokenizer:, random: Random.new(42), n_layer: 1, n_embed: 16, block_size: 16,
                 n_head: 4)
    @random = random
    @vocab_size = tokenizer.vocab_size
    @n_layer = n_layer
    @n_embed = n_embed
    @block_size = block_size
    @n_head = n_head
    @head_dim = @n_embed / @n_head

    @wte = matrix(@vocab_size, @n_embed) # token embedding table
    @wpe = matrix(@block_size, @n_embed) # position embedding table
    @lm_head = matrix(@vocab_size, @n_embed) # project hidden state to next token logits

    @layers = Array.new(n_layer) do
      Layer.new(attn_wq: matrix(n_embed, n_embed),
                attn_wk: matrix(n_embed, n_embed),
                attn_wv: matrix(n_embed, n_embed),
                attn_wo: matrix(n_embed, n_embed),
                mlp_fc1: matrix(4 * n_embed, n_embed),
                mlp_fc2: matrix(n_embed, 4 * n_embed))
    end
  end

  def gpt(token_id, pos_id, keys, values)
    token_embedding = @wte[token_id]
    position_embedding = @wpe[pos_id]
    x = token_embedding.zip(position_embedding).map { |token, position| token + position }
    x = root_mean_square_normalization(x)
    @layers.each_with_index do |layer, layer_index|
      # Multi head attention block
      x_residual = x
      x = root_mean_square_normalization(x)
      q = linear_transformation(x, layer.attn_wq)
      k = linear_transformation(x, layer.attn_wk)
      v = linear_transformation(x, layer.attn_wv)
      keys[layer_index] << k
      values[layer_index] << v

      x_attention = @n_head.times.flat_map do |head|
        offset = head * @head_dim
        head_query = q.slice(offset, @head_dim)
        head_keys = keys[layer_index].map { |key| key.slice(offset, @head_dim) }
        head_values = values[layer_index].map { |value| value.slice(offset, @head_dim) }

        attention_logits = head_keys.map do |key|
          head_query.zip(key).sum do |qj, kj|
            qj * kj
          end / Math.sqrt(@head_dim)
        end

        attention_weights = softmax(attention_logits)

        Array.new(@head_dim) do |j|
          head_values.zip(attention_weights).sum { |value, weight| value[j] * weight }
        end
      end

      x = linear_transformation(x_attention, layer.attn_wo)
      x = x.zip(x_residual).map { |a, b| a + b }

      # MLP block
      x_residual = x
      x = root_mean_square_normalization(x)
      x = linear_transformation(x, layer.mlp_fc1)
      x = x.map(&:relu)
      x = linear_transformation(x, layer.mlp_fc2)
      x = x.zip(x_residual).map { |a, b| a + b }
    end

    linear_transformation(x, @lm_head)
  end

  private

  def linear_transformation(vector, weights_matrix)
    weights_matrix.map do |row|
      row.zip(vector).sum do |weight, input_value|
        weight * input_value
      end
    end
  end

  def softmax(logits)
    max_val = logits.max_by(&:data).data
    exps = logits.map { |val| (val - max_val).exp }
    total = exps.sum
    exps.map { |exp| exp / total }
  end

  def root_mean_square_normalization(vector)
    mean_square = vector.sum { |value| value**2 } / vector.length
    scale = (mean_square + 1e-5)**-0.5

    vector.map { |value| value * scale }
  end

  def matrix(n_output_features, n_input_features, standard_deviation: 0.08)
    Array.new(n_output_features) do
      Array.new(n_input_features) { Value.new(gaussian(standard_deviation: standard_deviation)) }
    end
  end

  def gaussian(mean: 0.0, standard_deviation: 1.0)
    u1 = 1.0 - @random.rand
    u2 = @random.rand

    standard_normal = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math::PI * u2)

    mean + (standard_deviation * standard_normal)
  end
end

tokenizer = Tokenizer.new(input)
model = Model.new(tokenizer: tokenizer)
