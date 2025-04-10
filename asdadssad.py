import tensorflow as tf

print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
print(tf.config.list_physical_devices('GPU'))

if tf.config.list_physical_devices('GPU'):
    try:
        # GPU'da bir tensör oluşturun
        with tf.device('/GPU:0'):
            a = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
            b = tf.constant([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
            c = tf.matmul(a, b)
        print("GPU'da Matris Çarpımı Sonucu:", c)
    except RuntimeError as e:
        print(e)
else:
    print("GPU'lar algılanamadı.")