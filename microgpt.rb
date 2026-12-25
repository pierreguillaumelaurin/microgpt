input = File.read('input.txt')
docs = input.lines.map(&:chomp).shuffle

class Tokenizer
  attr_reader :bos, :uniq_chars

  def initialize(text)
    @uniq_chars = text.chars.uniq
    @bos = @uniq_chars.length
  end

  def vocab_size
    @uniq_chars.length + 1 # 1 for bos
  end
end

class Value
  attr_reader :children, :local_grads
  attr_accessor :grad, :data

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

  def backward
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
  attr_reader :block_size, :random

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

  def params
    layer_weights = @layers.map { |layer| layer.to_h.values }

    [@wte, @wpe, @lm_head, layer_weights].flatten
  end

  def n_layers
    @layers.length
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

  def softmax(logits)
    max_val = logits.max_by(&:data).data
    exps = logits.map { |val| (val - max_val).exp }
    total = exps.sum
    exps.map { |exp| exp / total }
  end

  private

  def linear_transformation(vector, weights_matrix)
    weights_matrix.map do |row|
      row.zip(vector).sum do |weight, input_value|
        weight * input_value
      end
    end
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

tokenizer = Tokenizer.new(docs.join)
model = Model.new(tokenizer: tokenizer)

learning_rate = 0.01
beta1 = 0.85
beta2 = 0.99
epsilon_adam = 1e-8

params = model.params
first_moment_buffer = [0.0] * params.length
second_moment_buffer = [0.0] * params.length

steps = 1000
steps.times do |step|
  doc = docs[step % docs.length]
  tokens = [tokenizer.bos] + doc.each_char.map do |ch|
    tokenizer.uniq_chars.index(ch)
  end + [tokenizer.bos]
  sequence_length = [model.block_size, tokens.length - 1].min

  # Build the computation graph all the way to the loss
  key = Array.new(model.n_layers) { [] }
  value = Array.new(model.n_layers) { [] }
  losses = []

  sequence_length.times do |pos_id|
    token_id = tokens[pos_id]
    target_id = tokens[pos_id + 1]
    logits = model.gpt(token_id, pos_id, key, value)
    probabilities = model.softmax(logits)
    loss_target = probabilities[target_id].log * -1
    losses << loss_target
  end
  loss = losses.sum / sequence_length
  loss.backward

  # Adam optimizer update: update the model parameters based on the corresponding gradients
  linear_learning_rate_decay = learning_rate * (1 - step.fdiv(steps))

  params.each_with_index do |param, i|
    first_moment_buffer[i] = (beta1 * first_moment_buffer[i]) + ((1 - beta1) * param.grad)
    second_moment_buffer[i] = (beta2 * second_moment_buffer[i]) + ((1 - beta2) * (param.grad**2))
    m_hat = first_moment_buffer[i] / (1 - (beta1**(step + 1)))
    v_hat = second_moment_buffer[i] / (1 - (beta2**(step + 1)))
    param.data -= linear_learning_rate_decay * m_hat / (Math.sqrt(v_hat) + epsilon_adam)
    param.grad = 0
  end
end

# Inference
temperature = 0.9
puts "\n ---- inference (new, hallucinated names) ----"

20.times do |sample_idx|
  key = Array.new(model.n_layers) { [] }
  value = Array.new(model.n_layers) { [] }
  token_id = tokenizer.bos
  sample = []
  model.block_size.times do |pos_id|
    logits = model.gpt(token_id, pos_id, key, value)
    probabilities = model.softmax(logits.map { |logit| logit / temperature })
    random = model.random.rand
    token_id = probabilities.find_index do |p|
      (random -= p.data).negative?
    end || (probabilities.length - 1)

    break if token_id == tokenizer.bos

    sample << tokenizer.uniq_chars[token_id]
  end
  puts "Sample #{sample_idx + 1}: #{sample.join}"
end
