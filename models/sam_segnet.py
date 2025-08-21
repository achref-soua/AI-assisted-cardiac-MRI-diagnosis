import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, BatchNormalization, Activation, Reshape, Add
from tensorflow.keras.models import Model

def SAM_block(input_layer, nb_filters, kernel_size=(3, 3), padding='same', strides=(1, 1)):
    x = Conv2D(nb_filters, kernel_size, padding=padding, strides=strides)(input_layer)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    x1 = Conv2D(nb_filters, kernel_size, padding=padding, strides=strides)(x)
    x1 = BatchNormalization()(x1)

    x2 = Conv2D(nb_filters, kernel_size, padding=padding, strides=strides)(x)
    x2 = BatchNormalization()(x2)
    x2 = Activation('relu')(x2)
    x2 = Conv2D(nb_filters, kernel_size, padding=padding, strides=strides)(x2)
    x2 = BatchNormalization()(x2)

    added = Add()([x1, x2])
    added = Activation('relu')(added)

    return added

def segnet_sam():
    img_input = Input(shape=(128, 128, 1))

    # Encoding layer (use SAM_block instead of Conv2D)
    x = SAM_block(img_input, 64)
    x = MaxPooling2D()(x)
    x = SAM_block(x, 128)
    x = MaxPooling2D()(x)
    x = SAM_block(x, 256)
    x = MaxPooling2D()(x)
    x = SAM_block(x, 512)
    x = MaxPooling2D()(x)

    # Decoding layer (use SAM_block instead of Conv2DTranspose)
    x = UpSampling2D()(x)
    x = SAM_block(x, 512)
    x = UpSampling2D()(x)
    x = SAM_block(x, 256)
    x = UpSampling2D()(x)
    x = SAM_block(x, 128)
    x = UpSampling2D()(x)
    x = SAM_block(x, 64)

    # Output layer
    x = Conv2D(4, (1, 1), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('softmax')(x)
    pred = Reshape((128, 128, 4))(x)

    model = Model(inputs=img_input, outputs=pred)

    return model
