import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Dropout, UpSampling2D, Concatenate, BatchNormalization, Activation, Add, Conv2DTranspose
from tensorflow.keras.models import Model

def unet_multiclass(input_shape=(128, 128, 1), n_classes=4):
    def conv_block(input, filters, kernel_size=3, strides=1, padding='same'):
        x = Conv2D(filters, kernel_size, strides=strides, padding=padding)(input)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        x = Conv2D(filters, kernel_size, strides=strides, padding=padding)(x)
        x = BatchNormalization()(x)

        input_res = Conv2D(filters, kernel_size=1, strides=strides, padding=padding)(input)
        input_res = BatchNormalization()(input_res)
        x = Add()([x, input_res])

        x = Activation('relu')(x)
        return x

    inputs = Input(shape=input_shape)

    # Contracting path
    conv1 = conv_block(inputs, 32)
    pool1 = MaxPooling2D(pool_size=(2, 2))(conv1)

    conv2 = conv_block(pool1, 64)
    pool2 = MaxPooling2D(pool_size=(2, 2))(conv2)

    conv3 = conv_block(pool2, 128)
    pool3 = MaxPooling2D(pool_size=(2, 2))(conv3)

    conv4 = conv_block(pool3, 256)
    drop4 = Dropout(0.5)(conv4)
    pool4 = MaxPooling2D(pool_size=(2, 2))(drop4)

    # Bottom
    conv5 = conv_block(pool4, 512)
    drop5 = Dropout(0.5)(conv5)

    # Expanding path
    up6 = Conv2DTranspose(256, kernel_size=2, strides=2, padding='same')(drop5)
    res6 = Conv2D(256, kernel_size=1, padding='same')(conv4)
    up6 = Concatenate()([up6, res6])
    conv6 = conv_block(up6, 256)

    up7 = Conv2DTranspose(128, kernel_size=2, strides=2, padding='same')(conv6)
    res7 = Conv2D(128, kernel_size=1, padding='same')(conv3)
    up7 = Concatenate()([up7, res7])
    conv7 = conv_block(up7, 128)

    up8 = Conv2DTranspose(64, kernel_size=2, strides=2, padding='same')(conv7)
    res8 = Conv2D(64, kernel_size=1, padding='same')(conv2)
    up8 = Concatenate()([up8, res8])
    conv8 = conv_block(up8, 64)

    up9 = Conv2DTranspose(32, kernel_size=2, strides=2, padding='same')(conv8)
    res9 = Conv2D(32, kernel_size=1, padding='same')(conv1)
    up9 = Concatenate()([up9, res9])
    conv9 = conv_block(up9, 32)
    
    outputs = Conv2D(n_classes, kernel_size=1, activation='softmax')(conv9)

    model = Model(inputs, outputs)
    return model