import tensorflow as tf

def parse(rec):
    spec = {
        "x_ref": tf.io.FixedLenFeature([], tf.string),
        "x_alt": tf.io.FixedLenFeature([], tf.string),
        "gene_id": tf.io.FixedLenFeature([], tf.string),
        "transcript_id": tf.io.FixedLenFeature([], tf.string),
        "chrom": tf.io.FixedLenFeature([], tf.string),
        "mutation_pos": tf.io.FixedLenFeature([], tf.int64),
        "strand": tf.io.FixedLenFeature([], tf.string),
        "tss_dist": tf.io.FixedLenFeature([], tf.int64),
        "z": tf.io.FixedLenFeature([], tf.float32),
    }
    ex = tf.io.parse_single_example(rec, spec)
    x_ref = tf.io.parse_tensor(ex["x_ref"], out_type=tf.float32)  # [L,4]
    x_alt = tf.io.parse_tensor(ex["x_alt"], out_type=tf.float32)  # [L,4]
    return (x_ref, x_alt), (ex["z"], ex["gene_id"], ex["transcript_id"], ex["tss_dist"], ex['strand'], ex['chrom'], ex['mutation_pos'])

ds = tf.data.TFRecordDataset(["data/processed/chr20.tfr"], compression_type="ZLIB").map(parse).batch(2)
for (x_ref, x_alt), (z, gene_id, tid, dist,strand, chrom,mutation_pos ) in ds.take(1):
    print(x_ref.shape, x_alt.shape, z.numpy(), gene_id.numpy(), tid.numpy(), dist.numpy(), strand.numpy(), chrom.numpy(), mutation_pos.numpy())


